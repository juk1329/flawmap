"""How far a run's fitted plate is from the item the LiDAR saw, and what that does to the texture
(the non-plate diagnosis of 2026-11-26; also a check of how well a plate-shaped item fits its plate,
e.g. the curved glass edges of a Galaxy).

    python scripts/diag/shape_diag.py <run dir> [--pass NAME] [--out DIR] [--frames 6]

Writes into <out> (default <run>/diag/<pass>/):
  outline.jpg   the fitted plate's outline (red) over keyframes spread over the recording
  height.png    LiDAR surface minus the model's surface seen from above (mm), top view in the model frame
                (for a plate: the height over its flat top)
  relief.png    that height minus its best-fitting plane (mm): the part one shift per frame cannot remove
  smear.png     predicted parallax smear across the views (mm): |relief| x tan(view angle), 90th percentile
                over the keyframes that look at the cell. A texel sits on the plate's top face; where the real
                surface is h above it, a view at angle theta from the normal sees the feature h*tan(theta)
                away. One ECC shift per frame (texture.decompose, up to 4 mm) takes out a plane's offset and
                tilt but not a shift that changes over the surface (the relief).
  diag.json     the numbers: mask IoU, outline residual, height and smear percentiles inside the outline,
                texture alignment rounds, number of defects
Nothing of the run is changed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from flawmap.anchor.template import model_of_run
from flawmap.geometry.transforms import inv_T
from flawmap.io.stray import iter_frames, read_stray
from flawmap.surface.raycast import RaycastScene
from flawmap.utils.io import repo_root


def colour_map(v: np.ndarray, lo: float, hi: float, cmap=cv2.COLORMAP_TURBO, nan_rgb=(40, 40, 40)) -> np.ndarray:
    x = np.clip((np.nan_to_num(v, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1)
    img = cv2.applyColorMap((x * 255).astype(np.uint8), cmap)
    img[~np.isfinite(v)] = nan_rgb
    return img


def legend(img: np.ndarray, title: str, lo: float, hi: float, unit: str, cmap=cv2.COLORMAP_TURBO) -> np.ndarray:
    h, w = img.shape[:2]
    bar = cv2.applyColorMap(np.tile(np.linspace(0, 255, w).astype(np.uint8), (14, 1)), cmap)
    pad = np.full((60, w, 3), 255, np.uint8)
    cv2.putText(pad, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(pad, f"{lo:g} {unit}", (6, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(pad, f"{hi:g} {unit}", (w - 80, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    pad[24:38] = bar
    return np.vstack([pad, img])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--pass", dest="pass_name")
    ap.add_argument("--out")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--cell", type=float, default=2.0, help="grid cell of the height and smear maps (mm)")
    a = ap.parse_args()
    run = Path(a.run)
    rep = json.loads((run / "run.json").read_text())
    passes = rep["passes"]
    k = 0 if a.pass_name is None else [p["name"] for p in passes].index(a.pass_name)
    p = passes[k]
    root = Path(p["root"])
    root = root if root.is_absolute() else repo_root() / root
    out = Path(a.out) if a.out else run / "diag" / p["name"]
    out.mkdir(parents=True, exist_ok=True)
    model = model_of_run(rep)
    cap = read_stray(root)
    poses = json.loads((run / "passes" / p["name"] / "poses.json").read_text())
    reg = json.loads((run / "passes" / p["name"] / "registration.json").read_text())
    T_wcad = np.asarray(reg["T_world_cad"], float)
    T_cw = {int(i): np.asarray(poses["poses"][str(i)]["T_world_cam"], float) for i in poses["frames"]}
    T_cad_cam = {i: inv_T(T_wcad) @ T for i, T in T_cw.items()}
    ids = sorted(T_cad_cam)
    # --- the plate's frame: "up" is the world's up seen from the model; the top face is the plate's highest point along it
    up = inv_T(T_wcad)[:3, :3] @ np.array([0.0, 0.0, 1.0])
    up /= np.linalg.norm(up)
    V = model.mesh.vertices
    top = float((V @ up).max())
    # in-plane axes: the model's x and y made perpendicular to up
    e1 = np.array([1.0, 0, 0]) - up * up[0]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    L, W = model.spec.length, model.spec.width
    half = 0.5 * max(L, W) + 25.0
    n = int(np.ceil(2 * half / a.cell))
    # the plate's footprint in that grid
    scene = RaycastScene(model.mesh)
    gx = (np.arange(n) + 0.5) * a.cell - half
    GX, GY = np.meshgrid(gx, gx)
    P0 = GX[..., None] * e1 + GY[..., None] * e2 + (top + 40.0) * up
    dist = scene.first_hit_distance(P0.reshape(-1, 3), np.ascontiguousarray(np.broadcast_to(-up, (n * n, 3))))
    inside = np.isfinite(dist).reshape(n, n)
    # the model's own surface height (seen from above) over the top: 0 everywhere on a plate's flat top
    surf = np.where(inside, 40.0 - dist.reshape(n, n), np.nan)
    # --- LiDAR points of the keyframes in the plate frame
    cells, vals = [], []
    for i in ids[:: max(1, len(ids) // 60)]:
        d = cap.depth(i)
        if d is None:
            continue
        conf = cap.confidence(i)
        hh, ww = d.shape[:2]
        K = cap.K[i]
        sx, sy = ww / cap.width, hh / cap.height
        fx, fy = K[0, 0] * sx, K[1, 1] * sy
        cx, cy = (K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5
        vs, us = np.mgrid[0:hh, 0:ww]
        z = d.astype(np.float32)
        ok = (z > 0) & (z < 1500)
        if conf is not None and conf.shape == d.shape:
            ok &= conf >= 2
        pc = np.stack([(us - cx) / fx * z, (vs - cy) / fy * z, z], -1)[ok]
        T = T_cad_cam[i]
        pm = pc @ T[:3, :3].T + T[:3, 3]
        h = pm @ up - top
        u1, u2 = pm @ e1, pm @ e2
        iu = np.floor((u1 + half) / a.cell).astype(int)
        iv = np.floor((u2 + half) / a.cell).astype(int)
        sel = (iu >= 0) & (iu < n) & (iv >= 0) & (iv < n) & (h > -60) & (h < 120)
        cells.append(iv[sel] * n + iu[sel])
        vals.append(h[sel])
    lidar = np.full((n, n), np.nan)
    if cells:
        c_all, v_all = np.concatenate(cells), np.concatenate(vals)
        order = np.lexsort((v_all, c_all))
        c_all, v_all = c_all[order], v_all[order]
        uniq, start, count = np.unique(c_all, return_index=True, return_counts=True)
        for cid, s0, cn in zip(uniq, start, count):
            if cn >= 3:
                lidar.flat[cid] = float(v_all[s0 + cn // 2])
    # LiDAR surface minus the model's surface where the model is (and the raw LiDAR height elsewhere,
    # for the picture's floor)
    height = np.where(inside, lidar - surf, lidar)
    # --- relief: the height minus the plane that fits it best inside the outline. A plane offset or tilt
    # moves a feature by about the same amount everywhere in one view, which the per-frame ECC shift of
    # texture.decompose (up to 4 mm) can take out; what is left is the surface's own relief (and the
    # LiDAR's few-mm bias on dark or shiny faces goes with the plane).
    ys, xs = np.nonzero(np.isfinite(height) & inside)
    relief = np.full((n, n), np.nan)
    if len(ys) >= 10:
        A = np.stack([gx[xs], gx[ys], np.ones(len(xs))], 1)
        coef, *_ = np.linalg.lstsq(A, height[ys, xs], rcond=None)
        relief[ys, xs] = height[ys, xs] - A @ coef
    # --- predicted smear: |relief| * tan(angle between the view ray and the plate normal), 90th percentile over keyframes
    cams_c = np.array([T_cad_cam[i][:3, 3] for i in ids])
    smear = np.full((n, n), np.nan)
    for y, x in zip(ys, xs):
        P = gx[x] * e1 + gx[y] * e2 + top * up
        r = cams_c - P
        cosv = (r @ up) / np.linalg.norm(r, axis=1)
        cosv = cosv[cosv > 0.2]
        if len(cosv) < 3 or not np.isfinite(relief[y, x]):
            continue
        tan = np.sqrt(1 - cosv ** 2) / cosv
        smear[y, x] = float(np.percentile(abs(relief[y, x]) * tan, 90))
    hin = height[inside & np.isfinite(height)]
    rin = relief[inside & np.isfinite(relief)]
    sin_ = smear[inside & np.isfinite(smear)]
    # --- pictures
    lo, hi = -10.0, 30.0
    hm = colour_map(height, lo, hi)
    cv2.drawContours(hm, [c for c in cv2.findContours(inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]], -1,
                     (255, 255, 255), 1)
    scale = max(1, int(round(400 / n)))
    hm = cv2.resize(hm, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "height.png"), legend(hm, f"LiDAR minus model surface ({p['name']}), white = model outline", lo, hi, "mm"))
    sm = colour_map(smear, 0.0, 20.0, cmap=cv2.COLORMAP_INFERNO)
    cv2.drawContours(sm, [c for c in cv2.findContours(inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]], -1,
                     (255, 255, 255), 1)
    sm = cv2.resize(sm, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "smear.png"), legend(sm, "predicted smear from the relief, p90 over views", 0, 20, "mm",
                                              cmap=cv2.COLORMAP_INFERNO))
    rm = colour_map(relief, -10.0, 10.0, cmap=cv2.COLORMAP_TWILIGHT_SHIFTED)
    cv2.drawContours(rm, [c for c in cv2.findContours(inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]], -1,
                     (255, 255, 255), 1)
    rm = cv2.resize(rm, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "relief.png"), legend(rm, "relief: LiDAR height minus its best plane", -10, 10, "mm",
                                               cmap=cv2.COLORMAP_TWILIGHT_SHIFTED))
    # outline over keyframes
    pick = [ids[int(j)] for j in np.linspace(0, len(ids) - 1, a.frames).round()]
    tiles = []
    for i, img in iter_frames(root / "rgb.mp4", pick, scale=0.5):
        cam = cap.camera(i).scaled(0.5)
        hit = scene.cast(cam, T_cad_cam[i], step=1).hit
        t = img[:, :, ::-1].copy()
        cs, _ = cv2.findContours(hit.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(t, cs, -1, (0, 0, 255), 2)
        cv2.putText(t, f"#{i}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(t, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    cols = 3
    th, tw = tiles[0].shape[:2]
    sheet = np.full(((len(tiles) + cols - 1) // cols * th, cols * tw, 3), 255, np.uint8)
    for j, t in enumerate(tiles):
        r, c = divmod(j, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
    cv2.imwrite(str(out / "outline.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    pct = lambda v, q: None if len(v) == 0 else [round(float(x), 2) for x in np.percentile(v, q)]
    res = {"run": str(run), "pass": p["name"], "plate_mm": [round(L, 2), round(W, 2), round(model.spec.thickness, 2)],
           "mask_iou": p.get("mask_iou"), "registration_median_px": (p.get("registration") or {}).get("median_px"),
           "lidar_minus_model_mm_p10_50_90_99": pct(hin, [10, 50, 90, 99]), "cells_with_lidar_inside": int(len(hin)),
           "relief_mm_p1_50_99": pct(rin, [1, 50, 99]), "relief_abs_mm_p90": pct(np.abs(rin), [90]),
           "share_inside_relief_over_3mm": None if len(rin) == 0 else round(float(np.mean(np.abs(rin) > 3.0)), 3),
           "smear_p90_mm_p50_90": pct(sin_, [50, 90]),
           "texture_rounds": {c: v.get("rounds") for c, v in (rep.get("texture") or {}).items()},
           "n_defects": len(rep.get("defects", [])), "device_estimate": (rep.get("processing") or {}).get("device_estimate", {}).get("size_mm")}
    (out / "diag.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
