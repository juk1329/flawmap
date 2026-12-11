"""Register the reference model to a capture by aligning its silhouette with image edges.

Cameras are fixed (board poses, ~0.1 mm). The device pose ``T_world_cad`` starts from the printed
outline (``parametric.rest_pose``) and is refined in a few rounds:

1. cast the model into each selected view at half resolution and take the silhouette pixels with
   their 3D surface points and outward 2D normals;
2. at full resolution, search along each normal for the strongest intensity edge (sub-pixel by a
   parabola fit), preferring offsets near the prediction;
3. solve the 6-DoF update that moves the projected silhouette points onto those edges (robust
   least squares, Huber loss in pixels).

This is model-based edge tracking. IoU of masks was the first plan, but it is flat near the optimum
and SAM 2 masks are 256x256 internally (1-1.5 mm per mask pixel on a 1920x1440 frame).
Per-view residuals (px and mm) are kept: they measure registration quality and, along the frame,
are the raw signal for outline-changing dents.

**Mask term** (2026-11-17): with device masks (``anchor.locate``), every silhouette point also gets
a residual equal to its signed distance to the mask's boundary (``MaskField``), weighted by
``mask_weight * min(1, search / 6 px)``. The edges keep the sub-pixel precision; the masks keep the
outline off the wrong lines (floor-board seams pulled a COLMAP re-registration of the iPad screen
pass 1 cm off, mask IoU 0.879 against 0.984). Wide search windows get the full weight, the last
3 px rounds about half of it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..geometry.camera import Camera
from ..geometry.transforms import inv_T, se3_exp
from ..surface.raycast import RaycastScene
from ..utils.speed import fast
from .parametric import DeviceModel


@dataclass
class ViewEdges:
    frame: int
    X: np.ndarray          # (n,3) silhouette points, cad frame
    n2: np.ndarray         # (n,2) outward unit normals in the image
    target: np.ndarray     # (n,2) matched edge positions (px), NaN where none
    strength: np.ndarray   # (n,) edge strength at the match


@dataclass
class Registration:
    T_world_cad: np.ndarray
    rounds: list = field(default_factory=list)
    per_view: dict = field(default_factory=dict)       # frame -> {median_px, median_mm, n}
    edges: list = field(default_factory=list)          # final round: per view {frame, X (cad), r_px, r_mm}

    def to_json(self) -> dict:
        return {"T_world_cad": self.T_world_cad, "rounds": self.rounds, "per_view": self.per_view}


_GRADS: dict = {}


def _grad(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if fast("gradcache"):
        # gradcache (2026-11-30): the pose fits of a pass (the size estimate's and the run's, five joint fits each, and
        # the registrations) take the gradients of the same keyframes again and again (360 times on cc53). Kept per
        # frame array (the entry holds the array, so its id stays its own), the last 64 (22 MB each at 1920x1440),
        # read-only; dropped when the poses are done (pipeline)
        got = _GRADS.get(id(img))
        if got is not None and got[0] is img:
            return got[1]
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    out = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    if fast("gradcache"):
        for a in out:
            a.flags.writeable = False
        if len(_GRADS) >= 64:
            _GRADS.pop(next(iter(_GRADS)), None)
        _GRADS[id(img)] = (img, out)
    return out


def release_grads() -> None:
    """Drops the kept gradients (``gradcache``) once the pose fits are done."""
    _GRADS.clear()


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy


def _project(cam: Camera, T_cam_world: np.ndarray, Xw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pc = Xw @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    z = pc[:, 2]
    return np.stack([cam.fx * pc[:, 0] / z + cam.cx, cam.fy * pc[:, 1] / z + cam.cy], axis=1), z


def cast_pixels(scene_cad: RaycastScene, cam: Camera, T_cad_cam: np.ndarray, uv: np.ndarray):
    """Cast rays through continuous pixel coordinates ``uv`` (n,2); returns (hit, point_cad)."""
    d = cam.ray_dirs_cam(uv[:, 0], uv[:, 1])
    d = d / np.linalg.norm(d, axis=1, keepdims=True) @ T_cad_cam[:3, :3].T
    o = np.broadcast_to(T_cad_cam[:3, 3], d.shape)
    t, _, _, hit = scene_cad._cast(o, d)
    return hit, o + d * np.where(hit, t, 0.0)[:, None]


def silhouette_points(scene_cad: RaycastScene, cam: Camera, T_cad_cam: np.ndarray, scale: float = 0.5,
                      every: int = 3, bisect: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """3D points on the silhouette generator (cad frame) and outward image normals.

    The contour is found on a cast at ``scale`` and then located precisely by bisection along each
    normal at full resolution (hit -> miss), so the 3D point is the grazing point itself and not a
    surface point up to a few pixels inside the contour (that bias gave 0.19 mm / 0.07 deg pose
    errors on the synthetic captures)."""
    start = _contour_start(scene_cad, cam, T_cad_cam, scale, every)
    if start is None:
        return np.zeros((0, 3)), np.zeros((0, 2))
    q, n = start
    lo = np.full(len(q), -1.0 / scale)          # inside
    hi = np.full(len(q), 2.0 / scale)           # outside
    hit_lo, X = cast_pixels(scene_cad, cam, T_cad_cam, q + lo[:, None] * n)
    hit_hi, _ = cast_pixels(scene_cad, cam, T_cad_cam, q + hi[:, None] * n)
    valid = hit_lo & ~hit_hi
    for _ in range(bisect):
        mid = 0.5 * (lo + hi)
        hm, Xm = cast_pixels(scene_cad, cam, T_cad_cam, q + mid[:, None] * n)
        lo = np.where(hm, mid, lo)
        hi = np.where(hm, hi, mid)
        X = np.where(hm[:, None], Xm, X)
    return X[valid], n[valid]


def _contour_start(scene_cad: RaycastScene, cam: Camera, T_cad_cam: np.ndarray, scale: float, every: int):
    """The start of ``silhouette_points``: the contour pixels of the model's half-resolution mask, as
    full-resolution pixel positions ``q`` with outward image normals ``n``; None for a view that sees
    too little of the model."""
    c = cam.scaled(scale)
    m = scene_cad.cast_hit(c, T_cad_cam, step=1).astype(np.uint8)
    return _contour_from_mask(m, scale, every)


def _contour_from_mask(m: np.ndarray, scale: float, every: int):
    """The image part of ``_contour_start`` (the cast's mask -> contour pixels and normals)."""
    if m.sum() < 50:
        return None
    border = m & (1 - cv2.erode(m, np.ones((3, 3), np.uint8)))
    blur = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    if fast("silbatch"):
        # the same pixels in the same (row-major) order as np.nonzero, some ten times faster
        pts = cv2.findNonZero(border)
        pts = np.zeros((0, 2), np.int64) if pts is None else pts.reshape(-1, 2).astype(np.int64)
        vs, us = pts[:, 1], pts[:, 0]
    else:
        vs, us = np.nonzero(border)
    keep = (np.arange(len(vs)) % every) == 0
    vs, us = vs[keep], us[keep]
    n = -np.stack([gx[vs, us], gy[vs, us]], axis=1)
    nn = np.linalg.norm(n, axis=1)
    ok = nn > 1e-3
    vs, us, n = vs[ok], us[ok], n[ok] / nn[ok, None]
    # full-resolution pixel of the (inside) contour pixel centre
    q = np.stack([(us + 0.5) / scale - 0.5, (vs + 0.5) / scale - 0.5], axis=1)
    return q, n


def _cast_pixels_many(scene_cad: RaycastScene, queries: list) -> list:
    """``cast_pixels`` for several (cam, T_cad_cam, uv) at once: each query's rays are built by
    ``cast_pixels``' own expressions, all go to the GPU in one call, and each query's (hit, point) is
    made from its own slice as ``cast_pixels`` makes it. A ray's answer does not depend on the others."""
    parts = []
    for cam, T_cad_cam, uv in queries:
        d = cam.ray_dirs_cam(uv[:, 0], uv[:, 1])
        d = d / np.linalg.norm(d, axis=1, keepdims=True) @ T_cad_cam[:3, :3].T
        parts.append((np.broadcast_to(T_cad_cam[:3, 3], d.shape), d))
    if not parts:
        return []
    t, _, _, hit = scene_cad._cast(np.concatenate([o for o, _ in parts]), np.concatenate([d for _, d in parts]))
    out, a = [], 0
    for o, d in parts:
        b = a + len(d)
        h = hit[a:b]
        out.append((h, o + d * np.where(h, t[a:b], 0.0)[:, None]))
        a = b
    return out


def silhouette_points_many(scene_cad: RaycastScene, items: list, scale: float = 0.5, every: int = 3,
                           bisect: int = 7) -> list:
    """``silhouette_points`` of many views, [(cam, T_cad_cam), ...] -> [(X, n2), ...], the same arrays
    bit for bit (``silbatch``, 2026-11-30). The bisection's casts of all views go to the GPU together:
    nine calls in all instead of nine per view (a call of a few hundred rays cost about 1.1 ms of
    overhead, some 16 s of an iPad inspection)."""
    if not fast("silbatch") or getattr(scene_cad, "_warp", None) is None:
        return [silhouette_points(scene_cad, c, T, scale, every, bisect) for c, T in items]
    if fast("contourthreads") and len(items) > 1:
        # contourthreads (2026-11-30): the casts stay on this thread one after another (the GPU), and each view's
        # mask goes on to the same image steps (``_contour_from_mask``) in a thread while the next view is cast
        # (blur, Sobel and findNonZero were 5.9 s of the 14.5 s of a cc53 inspection's contour starts)
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(6) as pool:
            futs = [pool.submit(_contour_from_mask, scene_cad.cast_hit(c.scaled(scale), T, step=1).astype(np.uint8), scale, every)
                    for c, T in items]
            starts = [f.result() for f in futs]
    else:
        starts = [_contour_start(scene_cad, c, T, scale, every) for c, T in items]
    live = [k for k, st in enumerate(starts) if st is not None]
    if not live:
        return [(np.zeros((0, 3)), np.zeros((0, 2))) for _ in items]

    def cast_at(*offsets: dict) -> list:
        qs = [(items[k][0], items[k][1], starts[k][0] + offs[k][:, None] * starts[k][1]) for offs in offsets for k in live]
        res = _cast_pixels_many(scene_cad, qs)
        return [dict(zip(live, res[j * len(live):(j + 1) * len(live)])) for j in range(len(offsets))]

    lo = {k: np.full(len(starts[k][0]), -1.0 / scale) for k in live}       # inside
    hi = {k: np.full(len(starts[k][0]), 2.0 / scale) for k in live}        # outside
    r_lo, r_hi = cast_at(lo, hi)
    X = {k: r_lo[k][1] for k in live}
    valid = {k: r_lo[k][0] & ~r_hi[k][0] for k in live}
    for _ in range(bisect):
        mid = {k: 0.5 * (lo[k] + hi[k]) for k in live}
        r, = cast_at(mid)
        for k in live:
            hm, Xm = r[k]
            lo[k] = np.where(hm, mid[k], lo[k])
            hi[k] = np.where(hm, hi[k], mid[k])
            X[k] = np.where(hm[:, None], Xm, X[k])
    out = []
    for k, st in enumerate(starts):
        if st is None:
            out.append((np.zeros((0, 3)), np.zeros((0, 2))))
        else:
            out.append((X[k][valid[k]], st[1][valid[k]]))
    return out


def match_edges(gx: np.ndarray, gy: np.ndarray, p: np.ndarray, n2: np.ndarray, search: float,
                step: float = 0.5, min_strength: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """For each predicted point p and normal n2, the sub-pixel position of the strongest edge along
    the normal within +-search px (prior favouring small offsets)."""
    ts = np.arange(-search, search + 1e-9, step)
    X = p[:, None, 0] + ts[None, :] * n2[:, None, 0]
    Y = p[:, None, 1] + ts[None, :] * n2[:, None, 1]
    d = np.abs(_bilinear(gx, X.ravel(), Y.ravel()) * np.repeat(n2[:, 0], len(ts)) +
               _bilinear(gy, X.ravel(), Y.ravel()) * np.repeat(n2[:, 1], len(ts))).reshape(X.shape)
    prior = np.exp(-0.5 * (ts / (0.6 * search)) ** 2)
    k = np.argmax(d * prior[None, :], axis=1)
    peak = d[np.arange(len(k)), k]
    k0, k1 = np.clip(k - 1, 0, len(ts) - 1), np.clip(k + 1, 0, len(ts) - 1)
    a, b, c = d[np.arange(len(k)), k0], peak, d[np.arange(len(k)), k1]
    denom = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(np.abs(denom) > 1e-9, 0.5 * (a - c) / denom, 0.0)
    off = np.clip(off, -0.5, 0.5)
    t = ts[k] + off * step
    tgt = p + t[:, None] * n2
    bad = (peak < min_strength) | (k == 0) | (k == len(ts) - 1)
    tgt[bad] = np.nan
    return tgt, peak


class MaskField:
    """Signed distance to the boundary of a device mask, in full-frame pixels: negative inside,
    positive outside, zero on the boundary (half way between the last inside and first outside
    mask pixel). Points within 2 mask pixels of the image border get no residual: the mask's edge
    there is the image's, not the device's."""

    def __init__(self, mask: np.ndarray, frame_w: int, frame_h: int):
        m = (np.asarray(mask) > 0).astype(np.uint8)
        din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
        self.sd = (dout - din).astype(np.float32)
        self.h, self.w = m.shape
        self.sx, self.sy = self.w / frame_w, self.h / frame_h

    def __call__(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = (p[:, 0] + 0.5) * self.sx - 0.5
        y = (p[:, 1] + 0.5) * self.sy - 0.5
        ok = (x > 2) & (y > 2) & (x < self.w - 3) & (y < self.h - 3)
        return _bilinear(self.sd, x, y) / self.sx, ok


def mask_fields(masks: dict[int, np.ndarray] | None, cams: dict[int, Camera], views) -> dict[int, MaskField]:
    if not masks:
        return {}
    return {i: MaskField(masks[i], cams[i].width, cams[i].height) for i in views if i in masks}


def mask_weight_for(search: float, weight: float) -> float:
    return float(weight * min(1.0, search / 6.0))


def register_device(model: DeviceModel, frames: dict[int, np.ndarray], cams: dict[int, Camera],
                    T_world_cam: dict[int, np.ndarray], T_init: np.ndarray, views: list[int] | None = None,
                    searches: tuple[float, ...] = (12.0, 6.0, 4.0, 3.0, 3.0), huber_px: float = 1.0,
                    max_points_per_view: int = 600, masks: dict[int, np.ndarray] | None = None, mask_weight: float = 0.3,
                    mask_points_per_view: int = 200, log=print) -> Registration:
    """``masks``: device masks per frame (any size) for the mask term (module docstring)."""
    scene = RaycastScene(model.mesh, None)
    views = views or sorted(frames)
    grads = {i: _grad(frames[i]) for i in views}
    fields = mask_fields(masks, cams, views)
    T = T_init.copy()
    reg = Registration(T)
    rng = np.random.default_rng(0)
    for rnd, S in enumerate(searches):
        data, mdata = [], []
        unmatched = 0           # views whose outline met no image edge within S px (blur, glare, a low-contrast floor)
        wm = mask_weight_for(S, mask_weight) if fields else 0.0
        sils = silhouette_points_many(scene, [(cams[i], inv_T(T) @ T_world_cam[i]) for i in views])
        for i, (X, n2) in zip(views, sils):
            if len(X) == 0:
                continue
            if len(X) > max_points_per_view:
                sel = rng.choice(len(X), max_points_per_view, replace=False)
                X, n2 = X[sel], n2[sel]
            T_cam_world = inv_T(T_world_cam[i])
            Xw = X @ T[:3, :3].T + T[:3, 3]
            p, z = _project(cams[i], T_cam_world, Xw)
            tgt, strength = match_edges(*grads[i], p, n2, S)
            ok = np.isfinite(tgt[:, 0])
            # such a view adds nothing to the fit, and its empty residual would make its per-view median
            # NaN, and with it the pass's median (a 28 s phone recording, 2026-11-20, was rejected with a
            # well-fitted pose); its mask term still counts
            if ok.any():
                data.append((i, X[ok], n2[ok], tgt[ok], T_cam_world))
            else:
                unmatched += 1
            if wm > 0 and i in fields:
                _, inb = fields[i](p)
                Xm = X[inb]
                if len(Xm) > mask_points_per_view:
                    Xm = Xm[rng.choice(len(Xm), mask_points_per_view, replace=False)]
                if len(Xm):
                    mdata.append((i, Xm, T_cam_world))
        if not data:
            break

        def residuals(xi, with_mask=True):
            Tn = se3_exp(xi) @ T
            out = []
            for i, X, n2, tgt, Tcw in data:
                Xw = X @ Tn[:3, :3].T + Tn[:3, 3]
                p, _ = _project(cams[i], Tcw, Xw)
                out.append(np.einsum("ij,ij->i", p - tgt, n2))
            if with_mask:
                for i, Xm, Tcw in mdata:
                    p, _ = _project(cams[i], Tcw, Xm @ Tn[:3, :3].T + Tn[:3, 3])
                    out.append(wm * fields[i](p)[0])
            return np.concatenate(out)

        r0 = residuals(np.zeros(6), with_mask=False)
        # rotate about the device centre, not the board origin: express the update at the device
        c = T[:3, 3].copy()

        def residuals_centred(xi):
            w, v = xi[:3], xi[3:]
            v_eff = v - np.cross(w, c)     # rotation about c: x' = R(x - c) + c + v
            return residuals(np.concatenate([w, v_eff]))

        sol = least_squares(residuals_centred, np.zeros(6), loss="huber", f_scale=huber_px, x_scale=[1e-3] * 3 + [0.1] * 3,
                            max_nfev=60)
        w, v = sol.x[:3], sol.x[3:]
        T = se3_exp(np.concatenate([w, v - np.cross(w, c)])) @ T
        r1 = residuals(np.zeros(6), with_mask=False)
        info = {"round": rnd, "search_px": S, "n_points": int(len(r0)), "views": len(data), "views_unmatched": unmatched,
                "median_abs_px_before": float(np.median(np.abs(r0))),
                "median_abs_px_after": float(np.median(np.abs(r1))), "step_rot_deg": float(np.degrees(np.linalg.norm(w))),
                "step_mm": float(np.linalg.norm(v))}
        if mdata:
            ms = np.concatenate([fields[i](_project(cams[i], Tcw, Xm @ T[:3, :3].T + T[:3, 3])[0])[0] for i, Xm, Tcw in mdata])
            info.update(mask_weight=round(wm, 3), mask_points=int(len(ms)), mask_median_abs_px=round(float(np.median(np.abs(ms))), 2))
        reg.rounds.append(info)
        log(f"  register round {rnd}: {info['n_points']} edge points, |r| median {info['median_abs_px_before']:.2f} -> "
            f"{info['median_abs_px_after']:.2f} px, step {info['step_mm']:.3f} mm / {info['step_rot_deg']:.3f} deg"
            + (f"; mask {info['mask_median_abs_px']} px (w {info['mask_weight']})" if "mask_weight" in info else "")
            + (f"; {unmatched} views without an edge match" if unmatched else ""))
    # per-view quality with the final pose; the signed residuals (r > 0: the image edge lies inside
    # the model's silhouette, i.e. material is missing there) are kept for the outline channel
    for i, X, n2, tgt, Tcw in data:
        Xw = X @ T[:3, :3].T + T[:3, 3]
        p, z = _project(cams[i], Tcw, Xw)
        r = np.einsum("ij,ij->i", p - tgt, n2)
        mm = r * z / cams[i].fx
        reg.per_view[int(i)] = {"median_px": float(np.median(np.abs(r))), "median_mm": float(np.median(np.abs(mm))), "n": int(len(r))}
        reg.edges.append({"frame": int(i), "X": X, "r_px": r, "r_mm": mm})
    reg.T_world_cad = T
    return reg


def edge_residuals(model: DeviceModel, frames: dict[int, np.ndarray], cams: dict[int, Camera],
                   T_world_cam: dict[int, np.ndarray], T_world_cad: np.ndarray, views: list[int] | None = None,
                   search: float = 8.0, every: int = 1, max_points_per_view: int = 4000) -> list[dict]:
    """Signed silhouette-to-edge residuals of many views at a fixed (final) pose, for the outline
    channel. The registration itself uses ~36 views x 600 points; a dent a few mm long needs denser
    sampling around the frame (on the two-pass synthetic demo the registration's own points gave
    only 3,327 outline samples). The search reaches +-8 px: a 0.8 mm dent is ~4 px at 300 mm, and
    with the registration's final 3 px window the dent's own edge points fell outside and were
    dropped (no dent found on the synthetic test, 2026-11-15)."""
    scene = RaycastScene(model.mesh, None)
    out = []
    rng = np.random.default_rng(1)
    views = list(views or sorted(frames))
    sils = silhouette_points_many(scene, [(cams[i], inv_T(T_world_cad) @ T_world_cam[i]) for i in views], every=every)
    for i, (X, n2) in zip(views, sils):
        if len(X) == 0:
            continue
        if len(X) > max_points_per_view:
            sel = rng.choice(len(X), max_points_per_view, replace=False)
            X, n2 = X[sel], n2[sel]
        Tcw = inv_T(T_world_cam[i])
        Xw = X @ T_world_cad[:3, :3].T + T_world_cad[:3, 3]
        p, z = _project(cams[i], Tcw, Xw)
        gx, gy = _grad(frames[i])
        tgt, _ = match_edges(gx, gy, p, n2, search)
        ok = np.isfinite(tgt[:, 0])
        r = np.einsum("ij,ij->i", p[ok] - tgt[ok], n2[ok])
        out.append({"frame": int(i), "X": X[ok], "r_px": r, "r_mm": r * z[ok] / cams[i].fx})
    return out
