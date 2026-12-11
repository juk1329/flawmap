"""``surface.maps.collect_samples`` on the GPU (2026-11-30, the latency work of the 11-29 plan).

The inspection projects every texel of every chart into every keyframe (140 per pass; up to 3 M texels
per face on a 13-inch tablet) with numpy, about 0.5 s a keyframe. Here the per-texel work runs as torch
tensors on the GPU, by the expressions of ``collect_samples`` in their order:

- the model's quarter-resolution depth for the visibility test is cast as before (``RaycastScene.cast``,
  on the CPU side, exact) and only uploaded;
- projection, view direction, cosine, the in-frame and depth tests, the device mask test and the bilinear
  colour (``maps._bilinear_rgb``) in float64, then truncated to uint8 as numpy does;
- the cosine is stored as float16 rounded once (``utils.gpu.f64_to_f16``), as numpy's ``astype``.

The camera-frame points are a 3 x 3 product written out (numpy's BLAS may fuse multiply-adds), so a
projected position can differ in its last bits; a sample then differs only where that moves a
truncation or a test boundary (checked with ``scripts/timing/check_samples_gpu.py``). Off unless
``fast("samplesgpu")``; on any GPU error the numpy path runs.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np

from ..geometry.transforms import inv_T

# the frames are read-only numpy arrays; the GPU copies made of them are only read
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")


def collect_samples_gpu(model, geoms: dict, frames: dict, cams: dict, T_world_cam: dict, T_world_cad: np.ndarray,
                        min_cos: float = 0.15, depth_scale: float = 0.25, masks: dict | None = None,
                        mask_grow_px: int = 4) -> dict:
    """``collect_samples`` with the same arguments and result (``ChartMaps`` per chart, samples on the CPU)."""
    import torch

    from ..utils.gpu import f64_to_f16
    from .maps import ChartMaps, ViewSamples
    from .raycast import RaycastScene

    dev = "cuda"
    scene = RaycastScene(model.mesh, T_world_cad)
    order = sorted(frames)
    V = len(order)
    buf = {c: (np.zeros((V, len(g.point), 3), np.uint8), np.zeros((V, len(g.point)), np.float16)) for c, g in geoms.items()}
    # world points and normals as numpy computes them (once), then on the GPU
    Pw = {c: torch.from_numpy(g.point @ T_world_cad[:3, :3].T + T_world_cad[:3, 3]).to(dev) for c, g in geoms.items()}
    Nw = {c: torch.from_numpy(g.normal @ T_world_cad[:3, :3].T).to(dev) for c, g in geoms.items()}
    for vi, i in enumerate(order):
        cam, Twc = cams[i], T_world_cam[i]
        cq = cam.scaled(depth_scale)
        hq = scene.cast(cq, Twc, step=1)
        dmap = torch.from_numpy(np.where(hq.hit, hq.depth, np.inf).astype(np.float32)).to(dev)
        Tcw = inv_T(Twc)
        img = torch.from_numpy(np.ascontiguousarray(frames[i])).to(dev)
        H, W = img.shape[:2]
        mk = None
        if masks is not None and i in masks:
            m_np = masks[i]
            g = int(np.ceil(mask_grow_px * m_np.shape[1] / cam.width))
            if g > 0:
                m_np = cv2.dilate(m_np.astype(np.uint8), np.ones((2 * g + 1,) * 2, np.uint8)) > 0
            mk = torch.from_numpy(np.ascontiguousarray(m_np)).to(dev)
        R = torch.from_numpy(Tcw[:3, :3]).to(dev)
        t = torch.from_numpy(Tcw[:3, 3]).to(dev)
        c_w = torch.from_numpy(np.asarray(Twc[:3, 3], float)).to(dev)
        for c, geo in geoms.items():
            P = Pw[c]
            pc = (P[:, 0:1] * R[:, 0][None, :] + P[:, 1:2] * R[:, 1][None, :] + P[:, 2:3] * R[:, 2][None, :]) + t[None, :]
            z = pc[:, 2]
            u = cam.fx * pc[:, 0] / z + cam.cx
            v = cam.fy * pc[:, 1] / z + cam.cy
            view = c_w[None, :] - P
            nv = torch.sqrt((view[:, 0] * view[:, 0] + view[:, 1] * view[:, 1]) + view[:, 2] * view[:, 2])
            view = view / nv[:, None]
            N_ = Nw[c]
            cosv = (N_[:, 0] * view[:, 0] + N_[:, 1] * view[:, 1]) + N_[:, 2] * view[:, 2]
            ok = (z > 0) & (cosv > min_cos) & (u >= 1) & (u < cam.width - 2) & (v >= 1) & (v < cam.height - 2)
            okn = torch.nonzero(ok).squeeze(1)
            if okn.numel() == 0:
                continue
            uo, vo, zo = u[okn], v[okn], z[okn]
            uq = torch.clamp(torch.round((uo + 0.5) * depth_scale - 0.5).to(torch.int64), 0, dmap.shape[1] - 1)
            vq = torch.clamp(torch.round((vo + 0.5) * depth_scale - 0.5).to(torch.int64), 0, dmap.shape[0] - 1)
            dref = dmap[vq, uq]
            vis = zo <= (dref + 0.6).to(torch.float64) + 0.004 * zo     # float32 + 0.6 first, as numpy
            idx = okn[vis]
            if mk is not None and idx.numel():
                mu = torch.clamp(torch.floor((u[idx] + 0.5) * mk.shape[1] / cam.width).to(torch.int64), 0, mk.shape[1] - 1)
                mv = torch.clamp(torch.floor((v[idx] + 0.5) * mk.shape[0] / cam.height).to(torch.int64), 0, mk.shape[0] - 1)
                idx = idx[mk[mv, mu]]
            if idx.numel() == 0:
                continue
            # maps._bilinear_rgb (gather8): coordinates clipped, neighbours as float32, the blend in float64
            x = torch.clamp(u[idx], 0, W - 1.001)
            y = torch.clamp(v[idx], 0, H - 1.001)
            x0, y0 = x.to(torch.int64), y.to(torch.int64)
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            p00, p01 = img[y0, x0].to(torch.float32).double(), img[y0, x0 + 1].to(torch.float32).double()
            p10, p11 = img[y0 + 1, x0].to(torch.float32).double(), img[y0 + 1, x0 + 1].to(torch.float32).double()
            val = (p00 * (1 - fx) + p01 * fx) * (1 - fy) + (p10 * (1 - fx) + p11 * fx) * fy
            n = len(geo.point)
            rgb_row = torch.zeros((n, 3), dtype=torch.uint8, device=dev)
            rgb_row[idx] = torch.clamp(val, 0, 255).to(torch.uint8)
            cs_row = torch.zeros(n, dtype=torch.float16, device=dev)
            cs_row[idx] = f64_to_f16(cosv[idx])
            rgb, cs = buf[c]
            rgb[vi] = rgb_row.cpu().numpy()
            cs[vi] = cs_row.cpu().numpy()
    out = {}
    for c, g in geoms.items():
        rgb, cs = buf[c]
        out[c] = ChartMaps(g, ViewSamples(order, rgb, cs))
    return out


_LAB = None


def lab_tables():
    """OpenCV's Lab (uint8 L, a, b) of every 8-bit RGB colour, index (r << 16) | (g << 8) | b, on the GPU: the
    values ``maps.lab_of`` gets from ``cv2.cvtColor`` (built once by cv2 itself)."""
    global _LAB
    if _LAB is None:
        import torch

        idx = np.arange(1 << 24, dtype=np.uint32)
        rgb = np.stack([(idx >> 16) & 255, (idx >> 8) & 255, idx & 255], -1).astype(np.uint8).reshape(4096, 4096, 3)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)
        _LAB = torch.from_numpy(np.ascontiguousarray(lab)).cuda()
    return _LAB


def compute_stats_gpu(cm, good_cos: float = 0.5, min_cos: float = 0.3, chunk: int = 400_000) -> dict:
    """``maps.compute_stats`` on the GPU, the same arrays: Lab from OpenCV's own table, the percentiles of
    ``maps.masked_percentiles`` (+inf for unseen rows, sort, index round((q / 100) (n - 1)))."""
    import torch

    from ..utils.gpu import free_bytes

    dev = "cuda"
    s = cm.samples
    V, N = s.cos.shape
    # texels per chunk from the free memory (about 48 bytes per view and texel at the peak, the sorts included), so
    # a crowded GPU gets smaller chunks instead of running out (2026-11-30); each texel's numbers do not depend on it
    chunk = int(max(20_000, min(chunk, 0.5 * free_bytes() / (48.0 * max(V, 1)))))
    out = {k: np.empty(N, np.float32) for k in ("L50", "L25", "L80", "a50", "b50")}
    rgb50 = np.empty((N, 3), np.float32)
    n_seen = np.empty(N, np.int32)
    n_good = np.empty(N, np.int32)
    tab = lab_tables()
    sc = torch.tensor(np.float32(100.0 / 255.0), device=dev)

    def pct(values, vis, n, qs):
        x = torch.sort(torch.where(vis, values, torch.full_like(values, float("inf"))), dim=0).values
        res = []
        for q in qs:
            k = torch.clamp(torch.round((q / 100.0) * (n.to(torch.float64) - 1)).to(torch.int64), 0, V - 1)
            v = torch.gather(x, 0, k[None, :])[0]
            res.append(torch.where(n > 0, v, torch.full_like(v, float("nan"))).cpu().numpy())
        return res

    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        cosf = torch.from_numpy(np.ascontiguousarray(s.cos[:, a:b])).to(dev).to(torch.float32)
        vis = cosf >= min_cos
        n = vis.sum(0)
        rgb = torch.from_numpy(np.ascontiguousarray(s.rgb[:, a:b])).to(dev)
        key = (rgb[..., 0].to(torch.int64) << 16) | (rgb[..., 1].to(torch.int64) << 8) | rgb[..., 2].to(torch.int64)
        lab = tab[key].to(torch.float32)
        L = lab[..., 0] * sc
        A = lab[..., 1] - 128.0
        B_ = lab[..., 2] - 128.0
        out["L50"][a:b], out["L25"][a:b], out["L80"][a:b] = pct(L, vis, n, (50, 25, 80))
        out["a50"][a:b], = pct(A, vis, n, (50,))
        out["b50"][a:b], = pct(B_, vis, n, (50,))
        for k in range(3):
            rgb50[a:b, k], = pct(rgb[..., k].to(torch.float32), vis, n, (50,))
        n_seen[a:b] = n.to(torch.int32).cpu().numpy()
        n_good[a:b] = (cosf >= good_cos).sum(0).to(torch.int32).cpu().numpy()
    stats = {"n_seen": n_seen, "n_good": n_good, "med_lab": np.stack([out["L50"], out["a50"], out["b50"]], -1), "med_rgb": rgb50,
             "low_L": out["L25"], "high_L": out["L80"]}
    cm.stats = stats
    return stats
