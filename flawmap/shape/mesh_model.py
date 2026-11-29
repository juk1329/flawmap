"""A device model built from the capture's own shape, for items that are not plates (2026-11-26 prototype).

The service's model is a plate (``anchor.parametric``, ``anchor.template``): a rounded box with two flat
faces and straight sides, at most about 15 mm thick. An opened clamshell (ex2, a Nintendo DS Lite: two
plates at about 155 degrees, 20-25 mm high at the hinge) cannot be one. Its texels then sit up to
~17 mm off the real surface, and the views disagree by more than the one ECC shift per frame takes out
(research doc 18.3).

Here the shape comes from the recording alone (no drawings, no generative models that invent surfaces):

1. **Silhouettes.** The SAM 2 device masks of the keyframes carve a voxel box over the footprint (visual
   hull, Laurentini 1994; ``shape.visual_hull.carve``). A silhouette does not care that the plastic is
   glossy black.
2. **LiDAR free space.** A voxel the depth camera saw through is empty: it lies more than ``free_mm``
   (or ``free_rel`` of the depth) in front of a confident measurement in enough frames. This is
   space carving with depth, the free-space rule of Curless & Levoy 1996. It opens concavities that no
   silhouette shows, such as the valley between the plates when the item lies face up.
3. **Surface.** Marching cubes on the smoothed occupancy; the largest component is kept and Taubin
   smoothed.
4. **Device model.** The mesh becomes a ``DeviceModel`` in a device frame, following the plate model:
   - Axes: x and y along the footprint's principal axes (y the long one), z normal to the floor. The
     visible side is +z for a screen-up recording and -z for a back-up one.
   - Charts by face normal: up is the face chart, down the other face, the sides the band.
   - Vertices are split at chart borders. Chart coordinates follow ``surface.maps.chart_geometry``.
   So samples, decomposition, detection, atlas and GLB run unchanged.

The poses are the recording's own (ARKit). This prototype does not refine them against the mesh's
outline, which the plate path does.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..anchor.parametric import CHARTS, PARTS, DeviceModel, DeviceSpec, _resample_closed
from ..geometry.mesh_io import LabeledMesh
from ..geometry.transforms import inv_T, make_T
from ..utils.logging import get_logger

log = get_logger("flawmap.shape")

FACE_COS = 0.5          # |normal . z| above this: a face chart; below: the band


def _grid(lo: np.ndarray, hi: np.ndarray, voxel: float) -> tuple[np.ndarray, tuple[int, int, int]]:
    n = np.maximum(np.ceil((hi - lo) / voxel).astype(int), 1)
    ax = [lo[k] + (np.arange(n[k]) + 0.5) * voxel for k in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1), tuple(int(x) for x in n)


def carve_votes(points_w: np.ndarray, cams: dict, T_world_cam: dict, masks: dict, chunk: int = 2_000_000):
    """For each world point: in how many masked views it falls outside the mask, and how many saw it
    (``shape.visual_hull.carve`` before its fixed threshold)."""
    N = len(points_w)
    out = np.zeros(N, np.int16)
    seen = np.zeros(N, np.int16)
    for a in range(0, N, chunk):
        P = points_w[a:a + chunk]
        for i, m in masks.items():
            cam = cams[i]
            Tcw = inv_T(T_world_cam[i])
            pc = P @ Tcw[:3, :3].T + Tcw[:3, 3]
            z = pc[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = cam.fx * pc[:, 0] / z + cam.cx
                v = cam.fy * pc[:, 1] / z + cam.cy
            ok = (z > 1) & (u >= 0) & (v >= 0) & (u < cam.width) & (v < cam.height)
            h, w = m.shape
            idx = np.flatnonzero(ok)
            mu = np.clip(((u[idx] + 0.5) * w / cam.width).astype(int), 0, w - 1)
            mv = np.clip(((v[idx] + 0.5) * h / cam.height).astype(int), 0, h - 1)
            seen[a + idx] += 1
            out[a + idx[~m[mv, mu]]] += 1
    return out, seen


def hull_of(out: np.ndarray, seen: np.ndarray, out_frac: float, min_views: int = 5) -> np.ndarray:
    """Occupied where at most max(2, ``out_frac`` x views) of the views that saw the point put it outside
    the mask: the camera drift a recording still has (a few mm, ARKit) moves some silhouettes off the
    object's edge, and a fixed 2 carved that edge away (the screen-up DS came out 112 mm wide, not 138)."""
    return (out <= np.maximum(2, np.floor(out_frac * seen))) & (seen >= min_views)


def without_thin_parts(occ: np.ndarray, voxel: float, min_part_mm: float) -> tuple[np.ndarray, int]:
    """Columns of ``occ`` (x, y, z) whose plan position survives an opening of the plan footprint by a disk
    of ``min_part_mm``: a strap or a cable lying beside the item goes, the item stays. Returns the
    occupancy and the number of plan cells removed."""
    import cv2 as _cv2

    plan = occ.any(axis=2).astype(np.uint8)
    r = max(1, int(round(0.5 * min_part_mm / voxel)))
    k = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    opened = _cv2.morphologyEx(plan, _cv2.MORPH_OPEN, k)
    from scipy import ndimage

    lab, n = ndimage.label(opened)
    if n > 1:
        sizes = ndimage.sum(opened, lab, range(1, n + 1))
        opened = (lab == (1 + int(np.argmax(sizes)))).astype(np.uint8)
    keep = opened.astype(bool)
    return occ & keep[:, :, None], int(plan.sum() - keep.sum())


def free_space(points_w: np.ndarray, cap, ids: list[int], T_world_cam: dict, hull_grid: tuple | None = None, free_mm: float = 4.0,
               free_rel: float = 0.02, min_conf: int = 2, chunk: int = 2_000_000) -> np.ndarray:
    """How many depth frames saw through each world point: it lies more than max(free_mm, free_rel x
    depth) in front of a confident LiDAR measurement along the camera's axis. ``hull_grid`` =
    (occupancy, origin, voxel): only depth pixels whose measured point lands on that hull (within
    ``free_mm``) count. A glass screen or glossy black plastic can send the LiDAR past the surface, and
    such a measurement would carve the item itself."""
    votes = np.zeros(len(points_w), np.int16)
    if hull_grid is not None:
        from scipy import ndimage

        hocc, horg, hvox = hull_grid
        grow = max(1, int(np.ceil(free_mm / hvox)))
        hdil = ndimage.binary_dilation(hocc, iterations=grow)
    for i in ids:
        d = cap.depth(i)
        if d is None:
            continue
        conf = cap.confidence(i)
        h, w = d.shape[:2]
        K = cap.K[i]
        sx, sy = w / cap.width, h / cap.height
        fx, fy = K[0, 0] * sx, K[1, 1] * sy
        cx, cy = (K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5
        Tcw = inv_T(T_world_cam[i])
        dd = d.astype(np.float32)
        good = (dd > 0) if conf is None or conf.shape != d.shape else ((dd > 0) & (conf >= min_conf))
        if hull_grid is not None:
            # the measured points of this frame: keep the pixels that hit the (grown) hull
            vs, us = np.mgrid[0:h, 0:w]
            pc = np.stack([(us - cx) / fx * dd, (vs - cy) / fy * dd, dd], -1).reshape(-1, 3)
            Twc = T_world_cam[i]
            pw = pc @ Twc[:3, :3].T + Twc[:3, 3]
            gi = np.floor((pw - horg) / hvox).astype(np.int64)
            inb = np.all((gi >= 0) & (gi < np.array(hdil.shape)), axis=1)
            on = np.zeros(len(pw), bool)
            on[inb] = hdil[gi[inb, 0], gi[inb, 1], gi[inb, 2]]
            good &= on.reshape(h, w)
        for a in range(0, len(points_w), chunk):
            P = points_w[a:a + chunk]
            pc = P @ Tcw[:3, :3].T + Tcw[:3, 3]
            z = pc[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                ui = np.round(fx * pc[:, 0] / z + cx).astype(np.int64)
                vi = np.round(fy * pc[:, 1] / z + cy).astype(np.int64)
            ok = (z > 30.0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            idx = np.flatnonzero(ok)
            dm = dd[vi[idx], ui[idx]]
            f = good[vi[idx], ui[idx]] & (z[idx] < dm - np.maximum(free_mm, free_rel * dm))
            votes[a + idx[f]] += 1
    return votes


def occupancy(cap, cams: dict, T_world_cam: dict, masks: dict, z_floor: float, centre_xy: np.ndarray, voxel: float = 0.75,
              half_mm: float = 200.0, max_height: float = 120.0, depth_ids: list[int] | None = None, max_free: int = 2,
              out_frac: float = 0.12, min_part_mm: float = 12.0, log=print) -> tuple[np.ndarray, np.ndarray, tuple, float, dict]:
    """Occupancy of the object on a voxel grid (world frame): silhouettes (tolerant to ``out_frac`` of the
    views, ``hull_of``), thin parts beside it removed (``without_thin_parts``), then LiDAR free space where
    the LiDAR lands on the hull (``free_space``). Coarse pass (3 mm) over a box round ``centre_xy`` to find
    the object, fine pass at ``voxel`` mm over its bounding box. Returns (occupied bool (nx, ny, nz), grid
    origin, shape, voxel, info)."""
    from scipy import ndimage

    lo = np.array([centre_xy[0] - half_mm, centre_xy[1] - half_mm, z_floor])
    hi = np.array([centre_xy[0] + half_mm, centre_xy[1] + half_mm, z_floor + max_height])
    G, shp = _grid(lo, hi, 3.0)
    occ = hull_of(*carve_votes(G, cams, T_world_cam, masks), out_frac).reshape(shp)
    occ, _ = without_thin_parts(occ, 3.0, min_part_mm)
    lab, n = ndimage.label(occ)
    if n == 0:
        raise ValueError("the silhouettes leave nothing over the floor")
    sizes = ndimage.sum(occ, lab, range(1, n + 1))
    keep = lab == (1 + int(np.argmax(sizes)))
    ix, iy, iz = np.nonzero(keep)
    pad = 8.0
    lo2 = np.array([lo[0] + ix.min() * 3.0 - pad, lo[1] + iy.min() * 3.0 - pad, z_floor])
    hi2 = np.array([lo[0] + (ix.max() + 1) * 3.0 + pad, lo[1] + (iy.max() + 1) * 3.0 + pad,
                    min(z_floor + max_height, z_floor + (iz.max() + 1) * 3.0 + pad)])
    log(f"  mesh: coarse hull {hi2[0] - lo2[0] - 2 * pad:.0f} x {hi2[1] - lo2[1] - 2 * pad:.0f} x {hi2[2] - z_floor - pad:.0f} mm")
    G, shp = _grid(lo2, hi2, voxel)
    hull = hull_of(*carve_votes(G, cams, T_world_cam, masks), out_frac).reshape(shp)
    hull, thin = without_thin_parts(hull, voxel, min_part_mm)
    hull = hull.ravel()
    ids = depth_ids if depth_ids is not None else sorted(masks)
    votes = free_space(G[hull], cap, ids, T_world_cam, hull_grid=(hull.reshape(shp), lo2, voxel))
    occ = hull.copy()
    occ[np.flatnonzero(hull)[votes > max_free]] = False
    info = {"voxel_mm": voxel, "box_mm": [round(float(x), 1) for x in (hi2 - lo2)], "hull_voxels": int(hull.sum()),
            "kept_after_free_space": int(occ.sum()), "depth_frames": len(ids), "out_frac": out_frac,
            "thin_parts_removed_mm2": round(thin * voxel * voxel, 1), "min_part_mm": min_part_mm}
    log(f"  mesh: hull {hull.sum()} voxels ({thin * voxel * voxel:.0f} mm2 of thin parts removed), "
        f"{int(hull.sum() - occ.sum())} carved by LiDAR free space ({len(ids)} depth frames)")
    return occ.reshape(shp), lo2, shp, voxel, info


def surface_mesh(occ: np.ndarray, origin: np.ndarray, voxel: float, smooth_sigma: float = 0.8, taubin: int = 10,
                 max_faces: int = 120_000):
    """Marching cubes of the occupancy (Gaussian-smoothed), largest component, Taubin smoothing, and a
    quadric-edge-collapse decimation to ``max_faces`` (pymeshlab) for the ray casts and the browser.
    Vertices in world mm."""
    import trimesh
    from scipy import ndimage
    from skimage.measure import marching_cubes

    vol = ndimage.gaussian_filter(np.pad(occ.astype(np.float32), 2), smooth_sigma)
    v, f, _, _ = marching_cubes(vol, level=0.5, spacing=(voxel, voxel, voxel))
    v = v - 2 * voxel + origin + 0.5 * voxel
    m = trimesh.Trimesh(v, f, process=True)
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        m = max(parts, key=lambda p: p.area)
    trimesh.smoothing.filter_taubin(m, iterations=taubin)
    if len(m.faces) > max_faces:
        try:
            import pymeshlab

            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32)))
            ms.meshing_decimation_quadric_edge_collapse(targetfacenum=max_faces, preservenormal=True, preservetopology=True)
            o = ms.current_mesh()
            m = trimesh.Trimesh(o.vertex_matrix(), o.face_matrix(), process=True)
        except Exception as e:      # the full mesh is still right, only heavier
            log.warning(f"  mesh: not decimated ({type(e).__name__}: {e})")
    m.fix_normals()
    return m


def plan_outline(V: np.ndarray, F: np.ndarray, res: float = 0.25, step: float = 0.25) -> np.ndarray:
    """The mesh's plan silhouette (x, y) as a closed polygon, clockwise seen from +z, starting at the
    top centre (the point of largest y near x = 0), resampled every ``step`` mm."""
    xy = V[:, :2]
    lo = xy.min(0) - 2.0
    size = np.ceil((xy.max(0) - lo + 2.0) / res).astype(int)
    img = np.zeros((size[1], size[0]), np.uint8)
    tri = np.round((xy[F] - lo) / res).astype(np.int32)
    cv2.fillPoly(img, list(tri), 1)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float) * res + lo + 0.5 * res
    area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    if area > 0:                       # counter-clockwise in (x, y up): reverse to clockwise
        c = c[::-1]
    top = np.argmax(c[:, 1] - 3.0 * np.abs(c[:, 0]))
    c = np.roll(c, -top, axis=0)
    seg = np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1)
    n = max(16, int(round(seg.sum() / step)))
    return _resample_closed(c, n)


def device_frame(V_world: np.ndarray, face_up: str, z_floor: float) -> np.ndarray:
    """``T_world_cad`` of the mesh: origin at the plan rectangle's centre and mid height, x/y along the
    sides of the footprint's minimum-area rectangle (y the long one), z up for a screen-up recording and
    down for back-up (so the visible side is the screen or back chart as in the plate model). The
    principal axes of an earlier version followed a strap and left the device turned in its charts."""
    xy = V_world[:, :2].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy)
    a = np.radians(ang)
    d1 = np.array([np.cos(a), np.sin(a)])
    d2 = np.array([-np.sin(a), np.cos(a)])
    ey = d1 if w >= h else d2                       # long side
    ex = np.array([ey[1], -ey[0]])                  # right-handed with z up
    R = np.column_stack([np.r_[ex, 0.0], np.r_[ey, 0.0], [0.0, 0.0, 1.0]])
    z_mid = 0.5 * (z_floor + V_world[:, 2].max())
    if face_up == "back":
        R = R @ np.diag([-1.0, 1.0, -1.0])           # 180 degrees about y: the visible side is -z
    return make_T(R, np.r_[cx, cy, z_mid])


def model_from_mesh(V_cad: np.ndarray, F: np.ndarray, name: str | None = None) -> DeviceModel:
    """A ``DeviceModel`` of a closed mesh in the device frame. Charts by face normal; vertices split at
    chart borders; chart coordinates as ``surface.maps.chart_geometry`` lays them out."""
    V_cad = np.asarray(V_cad, float)
    F = np.asarray(F, np.int64)
    tri = V_cad[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    fchart = np.where(n[:, 2] > FACE_COS, CHARTS.index("screen"), np.where(n[:, 2] < -FACE_COS, CHARTS.index("back"), CHARTS.index("frame")))
    W2 = float(np.abs(V_cad[:, 0]).max())
    L2 = float(np.abs(V_cad[:, 1]).max())
    z_front, z_back = float(V_cad[:, 2].max()), float(V_cad[:, 2].min())
    outline = plan_outline(V_cad, F)
    seg = np.linalg.norm(np.diff(np.vstack([outline, outline[:1]]), axis=0), axis=1)
    outline_s = np.r_[0.0, np.cumsum(seg)[:-1]]
    perimeter = float(seg.sum())
    # split vertices: one per (vertex, chart) pair used by a face
    key = F * len(CHARTS) + fchart[:, None]
    uniq, inv = np.unique(key.ravel(), return_inverse=True)
    old_v, vchart = uniq // len(CHARTS), (uniq % len(CHARTS)).astype(np.int64)
    V2 = V_cad[old_v]
    F2 = inv.reshape(F.shape)
    vuv = np.zeros((len(V2), 2))
    sc, bc, fc = (vchart == CHARTS.index(c) for c in ("screen", "back", "frame"))
    vuv[sc] = np.c_[V2[sc, 0] + W2, L2 - V2[sc, 1]]
    vuv[bc] = np.c_[W2 - V2[bc, 0], L2 - V2[bc, 1]]
    if fc.any():
        d = np.linalg.norm(V2[fc, None, :2] - outline[None, ::4], axis=2)
        vuv[fc] = np.c_[outline_s[::4][np.argmin(d, axis=1)], z_front - V2[fc, 2]]
    # a face's band coordinates must not wrap round the outline's start
    fs = vuv[F2, 0]
    wrap = (fchart == CHARTS.index("frame")) & (np.ptp(fs, axis=1) > 0.5 * perimeter)
    if wrap.any():
        for k in np.flatnonzero(wrap):
            for j in range(3):
                if vuv[F2[k, j], 0] < 0.25 * perimeter:
                    vuv = np.vstack([vuv, [vuv[F2[k, j], 0] + perimeter, vuv[F2[k, j], 1]]])
                    V2 = np.vstack([V2, V2[F2[k, j]]])
                    vchart = np.r_[vchart, vchart[F2[k, j]]]
                    F2[k, j] = len(V2) - 1
    label = np.array([PARTS.index(CHARTS[c]) for c in fchart], np.int32)
    T = z_front - z_back
    spec = DeviceSpec(name=name or f"촬영 메시 모델 {2 * L2:.1f} x {2 * W2:.1f} x {T:.1f} mm", slug="mesh", length=2 * L2, width=2 * W2,
                      thickness=T, corner=[], side_profile=[], camera={}, buttons=[], openings=[],
                      default_color={"frame": [60, 62, 66], "back": [70, 72, 76], "screen": [40, 40, 44], "camera": [40, 40, 44],
                                     "lens": [10, 10, 12], "button": [60, 62, 66]},
                      source="shape from the capture (silhouettes + LiDAR free space)", raw={"mesh": True})
    model = DeviceModel(spec, LabeledMesh(V2, F2, label), vchart, vuv, outline, outline_s, perimeter, z_front, z_back)
    return model


def build(cap, cams: dict, T_world_cam: dict, masks: dict, z_floor: float, centre_xy: np.ndarray, face_up: str,
          voxel: float = 0.75, depth_ids: list[int] | None = None, log=print) -> tuple[DeviceModel, np.ndarray, dict]:
    """The mesh model of one recording and its ``T_world_cad``; info for the report."""
    occ, origin, shp, vox, info = occupancy(cap, cams, T_world_cam, masks, z_floor, centre_xy, voxel=voxel, depth_ids=depth_ids, log=log)
    m = surface_mesh(occ, origin, vox)
    T_wc = device_frame(np.asarray(m.vertices), face_up, z_floor)
    Tcw = inv_T(T_wc)
    V_cad = np.asarray(m.vertices) @ Tcw[:3, :3].T + Tcw[:3, 3]
    model = model_from_mesh(V_cad, np.asarray(m.faces))
    info.update(faces=int(len(m.faces)), size_mm=[round(model.spec.length, 1), round(model.spec.width, 1), round(model.spec.thickness, 1)],
                perimeter_mm=round(model.perimeter, 1))
    log(f"  mesh: {len(m.faces)} faces, {model.spec.length:.1f} x {model.spec.width:.1f} x {model.spec.thickness:.1f} mm "
        f"(plan outline {model.perimeter:.0f} mm)")
    return model, T_wc, info


def save(model: DeviceModel, path: Path) -> None:
    """The model for later readers of the run (``anchor.template.model_of_run``)."""
    np.savez_compressed(path, vertices=model.mesh.vertices, faces=model.mesh.faces, face_label=model.mesh.face_label,
                        vchart=model.vchart, vuv=model.vuv, outline_xy=model.outline_xy, outline_s=model.outline_s,
                        perimeter=model.perimeter, z_front=model.z_front, z_back=model.z_back,
                        spec=json.dumps({"name": model.spec.name, "length": model.spec.length, "width": model.spec.width,
                                         "thickness": model.spec.thickness}))


def load(path: Path) -> DeviceModel:
    z = np.load(path)
    s = json.loads(str(z["spec"]))
    spec = DeviceSpec(name=s["name"], slug="mesh", length=s["length"], width=s["width"], thickness=s["thickness"], corner=[],
                      side_profile=[], camera={}, buttons=[], openings=[], source="shape from the capture", raw={"mesh": True})
    return DeviceModel(spec, LabeledMesh(z["vertices"], z["faces"], z["face_label"]), z["vchart"], z["vuv"], z["outline_xy"],
                       z["outline_s"], float(z["perimeter"]), float(z["z_front"]), float(z["z_back"]))
