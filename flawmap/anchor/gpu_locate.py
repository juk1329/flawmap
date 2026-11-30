"""The device locate's grid projections on the GPU, bit for bit (2026-11-30, the 11-29 plan's item 2-5).

``locate.footprint`` projects a 920 x 920 grid of floor points into every keyframe's mask (some 140 views,
three or four times per pass; 15.6 s of the cc53 inspection), and ``floor_outline._project_plane`` samples
a frame at a grid of floor points for each of 41 heights and 31 views (7.4 s, and 3.7 s more for the
mean of the three channels). Here the projections run on the GPU by numpy's own arithmetic
(``utils.exact_gpu``: the matrix products with numpy's fused multiply-adds, the rest elementwise and
correctly rounded), the frames are sampled like ``cv2.remap`` (``recon.gpu_c7.remap_u8_constant``,
OpenCV's integer weights), and the counts and grey means come back to numpy unchanged. Checked with
``scripts/timing/check_locate_gpu.py``; on any GPU error the numpy code runs.
"""
from __future__ import annotations

import numpy as np

from ..geometry.transforms import inv_T


def footprint_gpu(masks: dict, cams: dict, T_world_cam: dict, z: float, x0: float, y0: float, res: float,
                  n: int) -> tuple[np.ndarray, np.ndarray]:
    """``locate.footprint`` with the same arguments and the same arrays."""
    import torch

    from ..utils.exact_gpu import rows_affine3

    dev = "cuda"
    xs = x0 + (np.arange(n) + 0.5) * res
    ys = y0 - (np.arange(n) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    P = torch.from_numpy(np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)).to(dev)
    inside = torch.zeros(X.size, dtype=torch.int32, device=dev)
    seen = torch.zeros(X.size, dtype=torch.int32, device=dev)
    for i, m in masks.items():
        cam = cams[i]
        Tcw = inv_T(T_world_cam[i])
        pc = rows_affine3(P, Tcw[:3, :3].T, Tcw[:3, 3])
        zc = pc[:, 2]
        u = cam.fx * pc[:, 0] / zc + cam.cx
        v = cam.fy * pc[:, 1] / zc + cam.cy
        ok = (zc > 1.0) & (u > 2.0) & (v > 2.0) & (u < cam.width - 2.0) & (v < cam.height - 2.0)
        sx, sy = m.shape[1] / cam.width, m.shape[0] / cam.height
        mu = torch.clamp(((u + 0.5) * sx).to(torch.int64), 0, m.shape[1] - 1)
        mv = torch.clamp(((v + 0.5) * sy).to(torch.int64), 0, m.shape[0] - 1)
        mt = torch.from_numpy(np.ascontiguousarray(m)).to(dev)
        seen += ok.to(torch.int32)
        inside += (ok & mt[mv, mu]).to(torch.int32)
    inside = inside.cpu().numpy()
    seen = seen.cpu().numpy()
    share = np.where(seen > 0, inside / np.maximum(seen, 1), 0.0).reshape(n, n)
    return share.astype(np.float32), seen.reshape(n, n)


def plane_grey_gpu(frames: dict, cams: dict, T_world_cam: dict, ids: list, z: float, x0: float, y0: float,
                   res: float, nx: int, ny: int, scale: float) -> np.ndarray:
    """``floor_outline._project_plane(...).mean(-1)``: per view the grey (mean of the three channels) of
    the plane at height ``z``, NaN where the view does not see it; (V, ny, nx) float32."""
    import cv2
    import torch

    from ..recon.gpu_c7 import remap_u8_constant
    from ..utils.exact_gpu import left4

    dev = "cuda"
    xs = x0 + (np.arange(nx) + 0.5) * res
    ys = y0 - (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    P = torch.from_numpy(np.stack([X.ravel(), Y.ravel(), np.full(X.size, z), np.ones(X.size)])).to(dev)
    out = np.empty((len(ids), ny, nx), np.float32)
    three = torch.tensor(3.0, dtype=torch.float32, device=dev)
    for k, i in enumerate(ids):
        cam = cams[i].scaled(scale)
        img = frames[i] if scale == 1.0 else cv2.resize(frames[i], (cam.width, cam.height), interpolation=cv2.INTER_AREA)
        Xc = left4(inv_T(T_world_cam[i]), P)
        zc = Xc[2]
        u = (cam.fx * Xc[0] / zc + cam.cx).to(torch.float32)
        v = (cam.fy * Xc[1] / zc + cam.cy).to(torch.float32)
        ok = (zc > 0) & (u >= 1) & (v >= 1) & (u < img.shape[1] - 2) & (v < img.shape[0] - 2)
        it = torch.from_numpy(np.require(img, requirements=["C", "W"])).to(dev)
        s = remap_u8_constant(it, torch.nan_to_num(u, nan=-10.0), torch.nan_to_num(v, nan=-10.0)).to(torch.float32)
        g = ((s[:, 0] + s[:, 1]) + s[:, 2]) / three           # numpy's mean over three float32 values
        g = torch.where(ok, g, torch.full_like(g, float("nan")))
        out[k] = g.reshape(ny, nx).cpu().numpy()
    return out
