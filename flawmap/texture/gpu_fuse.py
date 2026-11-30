"""``decompose.fuse`` on the GPU (2026-11-30, the latency work of the 11-29 plan).

The same per-texel steps in the same arithmetic: float32 throughout as numpy does it, every sum over the
bins added bin after bin in bin order (numpy reduces an outer axis row by row, and its einsum over the
middle index adds term after term), the first minimum/maximum on ties, uint8 by truncation and float16
from float32 rounded once. The lightness of a colour comes from a table of OpenCV's Lab L for all 2^24
colours, built once by ``cv2.cvtColor`` itself, so it is the value ``maps.lab_of`` gives. The result is
the arrays of ``fuse`` bit for bit (``tests/unit/test_gpu_paths.py``). Used by ``decompose.decompose_chart``
with ``fast("fusegpu")``.
"""
from __future__ import annotations

import cv2
import numpy as np

_LUT = None


def lightness_table():
    """OpenCV's Lab L (uint8, 0-255) of every 8-bit RGB colour, index (r << 16) | (g << 8) | b, on the GPU."""
    global _LUT
    if _LUT is None:
        import torch

        idx = np.arange(1 << 24, dtype=np.uint32)
        rgb = np.stack([(idx >> 16) & 255, (idx >> 8) & 255, idx & 255], -1).astype(np.uint8).reshape(4096, 4096, 3)
        L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].reshape(-1)
        _LUT = torch.from_numpy(np.ascontiguousarray(L)).cuda()
    return _LUT


def fuse_gpu(samples: np.ndarray, res: np.ndarray, have: np.ndarray, tau: float = 1.8, delta: float = 5.0, support: float = 0.3,
             weight: np.ndarray | None = None, chunk: int = 400_000) -> dict:
    """``decompose.fuse`` (same arguments, same arrays)."""
    import torch

    dev = "cuda"
    B, N = have.shape
    lut = lightness_table()
    out = {"diffuse": np.zeros((N, 3), np.uint8), "excess": np.full((B, N), np.nan, np.float16), "spec_max": np.zeros(N, np.float32),
           "spec_mean": np.zeros(N, np.float32), "n_bins": np.zeros(N, np.uint8)}
    sc = torch.tensor(np.float32(100.0 / 255.0), device=dev)
    inf = torch.tensor(float("inf"), dtype=torch.float32, device=dev)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        h = torch.from_numpy(np.ascontiguousarray(have[:, a:b])).to(dev)
        r = torch.where(h, torch.from_numpy(np.ascontiguousarray(res[:, a:b])).to(dev).to(torch.float32), inf)
        rbest = r.min(0).values
        use = h & (r <= np.float32(tau) * rbest[None, :])
        w = torch.where(use, 1.0 / torch.clamp(r, min=np.float32(1e-3)) ** 2, torch.zeros_like(r))
        if weight is not None:
            w = w * torch.from_numpy(np.ascontiguousarray(weight[:, a:b])).to(dev)
        s8 = torch.from_numpy(np.ascontiguousarray(samples[:, a:b])).to(dev)
        key = (s8[..., 0].to(torch.int64) << 16) | (s8[..., 1].to(torch.int64) << 8) | s8[..., 2].to(torch.int64)
        L = lut[key].to(torch.float32) * sc                                   # maps.lab_of(...)[..., 0]
        # sup[j] = sum_k close[j, k] w[k], k in order (numpy's einsum "jkn,kn->jn")
        sup = torch.zeros_like(L)
        for k in range(B):
            sup = sup + (torch.abs(L - L[k][None, :]) <= delta).to(torch.float32) * w[k][None, :]
        tot = w[0].clone()
        for k in range(1, B):
            tot = tot + w[k]
        cand = use & (sup >= np.float32(support) * tot[None, :])
        Lc = torch.where(cand, L, inf)
        j_low = torch.argmin(Lc, 0)
        j_max = torch.argmax(torch.where(use, sup, torch.full_like(sup, -1.0)), 0)
        j = torch.where(torch.isfinite(Lc.min(0).values), j_low, j_max)
        Lj = torch.gather(L, 0, j[None, :])[0]
        inmode = use & (torch.abs(L - Lj[None, :]) <= delta)
        wb = torch.where(inmode, w, torch.zeros_like(w))
        rgb = s8.to(torch.float32)
        sw, col, Ls = wb[0].clone(), rgb[0] * wb[0][:, None], L[0] * wb[0]
        for k in range(1, B):
            sw = sw + wb[k]
            col = col + rgb[k] * wb[k][:, None]
            Ls = Ls + L[k] * wb[k]
        den = torch.clamp(sw, min=np.float32(1e-12))
        col = col / den[:, None]
        diffuse = torch.where((sw > 0)[:, None], torch.clamp(col, 0, 255), torch.zeros_like(col)).to(torch.uint8)
        Ld = Ls / den
        ex = torch.where(use, L - Ld[None, :], torch.full_like(L, float("nan")))
        nuse = use.sum(0)
        ex_max = torch.where(use, ex, torch.full_like(ex, float("-inf"))).max(0).values
        pos = torch.where(use, torch.clamp(ex, min=0), torch.zeros_like(ex))
        ps = pos[0].clone()
        for k in range(1, B):
            ps = ps + pos[k]
        smean = (ps.to(torch.float64) / torch.clamp(nuse, min=1).to(torch.float64)).to(torch.float32)
        out["diffuse"][a:b] = diffuse.cpu().numpy()
        # finite values only: numpy's float16 NaN (0x7e00) stays where nothing was used (torch writes 0x7fff)
        e16 = ex.to(torch.float16).cpu().numpy()
        fin = ~np.isnan(e16)
        out["excess"][:, a:b][fin] = e16[fin]
        out["spec_max"][a:b] = torch.where(nuse > 0, ex_max, torch.zeros_like(ex_max)).cpu().numpy()
        out["spec_mean"][a:b] = torch.where(nuse > 0, smean, torch.zeros_like(smean)).cpu().numpy()
        out["n_bins"][a:b] = torch.clamp(nuse, max=255).to(torch.uint8).cpu().numpy()
    return out
