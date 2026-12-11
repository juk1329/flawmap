"""C7's renders on the GPU for its choice of settings and its turntable test (2026-11-30).

``C7Hybrid.render_parts`` / ``render_from`` / ``render`` and ``metrics.turn_jump_only`` in torch, by the same
expressions: the plate's hits (``recon.gpu.GpuPlate``), the atlas and the stored views sampled like
``cv2.remap`` (map coordinates rounded to 1/32 pixel as OpenCV does; for the 8-bit views the same integer
weights and rounding, for the float atlas the same weights), C1 seen from the eye and from each bound view
(``PlateAppearance.predict``), and the blend of round 5 (``C2ULR.blend_parts``, ``share_of``). The scoring of
a render against the real frame (ECC shift, gain, PSNR) stays on the CPU (``metrics``).

What may still differ from the numpy renders is float rounding (the order of a few sums, acos of the
GPU), far below what the choice reads; near a tie the choice is decided by the numpy path again
(``C7Hybrid.tune``).
"""
from __future__ import annotations

import numpy as np

from ..anchor.parametric import CHARTS
from .candidates.c2_ulr import ANGLE_CAP, CAP_RAMP_DEG, HELD_REF_DEG, RAMP_FRAC, rank_ramp, select_views
from .candidates.plate_fit import _code
from .gpu import GpuPlate


def _taps(mx, my):
    """OpenCV's fixed-point map: integer pixel and 1/32 fractions of float32 map coordinates."""
    import torch

    X = torch.round(mx * 32.0).to(torch.int64)
    Y = torch.round(my * 32.0).to(torch.int64)
    x = torch.div(X, 32, rounding_mode="floor")
    y = torch.div(Y, 32, rounding_mode="floor")
    return x, y, X - 32 * x, Y - 32 * y


def remap_u8_constant(img, mx, my):
    """``cv2.remap(img, mx, my, INTER_LINEAR, BORDER_CONSTANT, 0)`` for an 8-bit image ``img`` (H, W, C) at
    points ``mx``, ``my`` (float32, (N,)): (N, C) uint8, the same integers as OpenCV."""
    import torch

    H, W = img.shape[:2]
    x, y, a, b = _taps(mx, my)
    out = torch.zeros((mx.shape[0], img.shape[2]), dtype=torch.int64, device=img.device)
    for dy, wy in ((0, 32 - b), (1, b)):
        for dx, wx in ((0, 32 - a), (1, a)):
            xx, yy = x + dx, y + dy
            ok = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
            v = img[yy.clamp(0, H - 1), xx.clamp(0, W - 1)].to(torch.int64)
            out += torch.where(ok[:, None], v, torch.zeros_like(v)) * (32 * wx * wy)[:, None]
    return ((out + (1 << 14)) >> 15).clamp(0, 255).to(torch.uint8)


def remap_f32_replicate(img, mx, my):
    """``cv2.remap(img, mx, my, INTER_LINEAR, BORDER_REPLICATE)`` for a float32 image (H, W, C): (N, C)."""
    import torch

    H, W = img.shape[:2]
    x, y, a, b = _taps(mx, my)
    fa, fb = a.to(torch.float32) / 32.0, b.to(torch.float32) / 32.0
    x0, x1 = x.clamp(0, W - 1), (x + 1).clamp(0, W - 1)
    y0, y1 = y.clamp(0, H - 1), (y + 1).clamp(0, H - 1)
    w00, w01 = ((1 - fb) * (1 - fa))[:, None], ((1 - fb) * fa)[:, None]
    w10, w11 = (fb * (1 - fa))[:, None], (fb * fa)[:, None]
    return ((img[y0, x0] * w00 + img[y0, x1] * w01) + img[y1, x0] * w10) + img[y1, x1] * w11


class GpuC7:
    """A loaded ``C7Hybrid`` (``c7``) rendered on the GPU."""

    def __init__(self, c7):
        import cv2
        import torch

        self.c, self.ctx = c7, c7.ctx
        self.dev = "cuda"
        self.gp = GpuPlate(self.ctx.model, self.dev)
        tex = cv2.cvtColor(cv2.imread(str(c7.art / "texture.jpg")), cv2.COLOR_BGR2RGB)
        self.atlas = torch.from_numpy(tex.astype(np.float32) / 255.0).to(self.dev)
        self.layout = self.ctx.bundle_layout()
        self.views = torch.from_numpy(np.stack(c7.views)).to(self.dev)              # (V, rows, cols, 4) uint8
        self.centers = torch.from_numpy(np.asarray(c7.centers, float)).to(self.dev)
        self.res = float(c7.meta["res_mm"])

    # ------------------------------------------------------------------ pieces
    def atlas_sample(self, chart, uv):
        import torch

        n = chart.shape[0]
        mx = torch.zeros(n, dtype=torch.float32, device=self.dev)
        my = torch.zeros(n, dtype=torch.float32, device=self.dev)
        for ci, c in enumerate(CHARTS):
            sel = chart == ci
            if not bool(sel.any()):
                continue
            x0, y0, res = self.layout[c]
            mx[sel] = ((x0 + uv[sel, 0] / res) - 0.5).to(torch.float32)
            my[sel] = ((y0 + uv[sel, 1] / res) - 0.5).to(torch.float32)
        out = remap_f32_replicate(self.atlas, mx, my)
        return torch.where((chart >= 0)[:, None], out, torch.zeros_like(out))

    def c1(self, uv32, d, n):
        """C1 seen along unit vectors ``d`` (to the camera, float64) at face points: code values (N, 3)."""
        import torch

        s = (d[:, 0] * n[:, 0] + d[:, 1] * n[:, 1]) + d[:, 2] * n[:, 2]
        w = (2 * s)[:, None] * n - d
        app = self.c.c1.app
        out = []
        with torch.no_grad():
            for k in range(0, uv32.shape[0], 400_000):
                sl = slice(k, k + 400_000)
                out.append(_code(app.predict(uv32[sl], d[sl].to(torch.float32), w[sl].to(torch.float32))))
        return torch.cat(out) if out else torch.zeros((0, 3), device=self.dev)

    def blend_parts(self, P, d, uv, eye: np.ndarray, extra: bool):
        """``C2ULR.blend_parts`` (``extra``: C1 seen from each bound view, C7's beta); ``uv`` float32."""
        import torch

        c = self.c
        e = eye / np.linalg.norm(eye)
        active = getattr(c, "active", None)
        near = select_views(c.vdirs, e, c.fixed, active=active)
        sel = rank_ramp(c.vdirs, e, near, c.fixed, getattr(c, "ramp", RAMP_FRAC), active=active)
        res = self.res
        mx = (uv[:, 0] / res - 0.5).to(torch.float32)
        my = (uv[:, 1] / res - 0.5).to(torch.float32)
        n = P.shape[0]
        out = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        out_ex = torch.zeros((n, 3), dtype=torch.float32, device=self.dev) if extra else None
        wsum = torch.zeros(n, dtype=torch.float32, device=self.dev)
        asum = torch.zeros(n, dtype=torch.float32, device=self.dev)
        tsum = torch.zeros(n, dtype=torch.float32, device=self.dev)
        uv32 = uv.to(torch.float32)
        nrm_face = self._n
        for j, k in enumerate(near):
            s = remap_u8_constant(self.views[k], mx, my).to(torch.float32) / 255.0
            dk = self.centers[k][None, :] - P
            dn = torch.sqrt((dk[:, 0] * dk[:, 0] + dk[:, 1] * dk[:, 1]) + dk[:, 2] * dk[:, 2])
            dk = dk / dn[:, None]
            cosv = torch.clamp((dk[:, 0] * d[:, 0] + dk[:, 1] * d[:, 1]) + dk[:, 2] * d[:, 2], -1, 1)
            th = torch.clamp(torch.rad2deg(torch.arccos(cosv)), min=0.05)
            w0 = (1.0 / th) * torch.clamp(1.0 - th / ANGLE_CAP, min=0) * s[:, 3].double()
            w = float(sel[j]) * w0
            out = (out.double() + w[:, None] * s[:, :3].double()).to(torch.float32)
            if extra and sel[j] > 0:
                out_ex = (out_ex.double() + w[:, None] * self.c1(uv32, dk, nrm_face).double()).to(torch.float32)
            wsum = (wsum.double() + w).to(torch.float32)
            asum = (asum.double() + w * s[:, 3].double()).to(torch.float32)
            tsum = (tsum.double() + w * th).to(torch.float32)
        ok = wsum > 1e-9
        den = torch.clamp(wsum, min=1e-9)
        ulr = out / den[:, None]
        cover = asum / den
        held = torch.clamp(wsum / ((1.0 - HELD_REF_DEG / ANGLE_CAP) / HELD_REF_DEG), 0, 1)
        t_eff = torch.where(ok, tsum / den, torch.full_like(tsum, ANGLE_CAP))
        near_cap = torch.clamp((ANGLE_CAP - t_eff) / CAP_RAMP_DEG, 0, 1)
        ex = out_ex / den[:, None] if extra else None
        return ulr, ok, cover, held, t_eff, near_cap, ex

    @staticmethod
    def share_of(parts, fade_deg):
        import torch

        _, ok, cover, held, t_eff, near_cap, _ = parts
        fade = torch.clamp((t_eff - fade_deg[0]) / (fade_deg[1] - fade_deg[0]), 0, 1)
        return torch.where(ok, (1.0 - fade) * cover * held * near_cap, torch.zeros_like(t_eff))

    # ------------------------------------------------------------------ renders
    def render_parts(self, view, need_c1v: bool) -> dict:
        """``C7Hybrid.render_parts`` as torch tensors (rgb and alpha (H, W, ...), the rest per face pixel)."""
        import torch

        h = self.gp.hits(view.K, view.W, view.H, view.T_cad_cam)
        H, W = view.H, view.W
        chart = h["chart"].reshape(-1)
        uv_all = h["uv"].reshape(-1, 2)
        rgb = self.atlas_sample(chart, uv_all).reshape(H, W, 3)
        out = {"rgb": rgb, "alpha": h["hit"].to(torch.float32)}
        m = h["chart"] == self.c.chart_i
        out["m"] = m
        if bool(m.any()):
            d = h["to_cam"][m]
            self._n = h["normal"][m]
            # float32 chart coordinates, as the numpy render passes them on (the lookups are computed from them)
            uv32 = h["uv"][m].to(torch.float32)
            base = self.c1(uv32, d, self._n)
            parts = self.blend_parts(h["point"][m], d, uv32, view.center, need_c1v)
            out.update(base=base, parts=parts, resid=(parts[0] - self.c.r_off) / self.c.r_scale,
                       dc=(base - parts[6]) if need_c1v else None)
        return out

    def render_from(self, rp: dict, fade, beta: float):
        import torch

        rgb, m = rp["rgb"].clone(), rp["m"]
        if bool(m.any()):
            share = self.share_of(rp["parts"], fade)
            corr = (1.0 - beta) * rp["dc"] if beta < 1.0 else 0.0
            rgb[m] = torch.clamp(rp["base"] + share[:, None] * (rp["resid"] - corr), 0, 1)
        return rgb, rp["alpha"]

    def render(self, view):
        """``C7Hybrid.render`` with its current fade and beta."""
        rp = self.render_parts(view, self.c.beta < 1.0)
        return self.render_from(rp, self.c.fade, self.c.beta)


def grid_psnr_g_gpu(c7, settings: list, frames: list[int]) -> list:
    """``C7Hybrid.grid_psnr_g`` with the renders on the GPU; the ECC shift, gain and PSNR of each render on the
    CPU in threads, as there."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from .metrics import _grad, align_shift, fit_gain, psnr

    from collections import deque

    ctx = c7.ctx
    g7 = GpuC7(c7)
    need_c1v = any(b < 1.0 for _, b in settings)
    per = [[] for _ in settings]
    pool = ThreadPoolExecutor(max_workers=min(len(settings), 9)) if settings else None

    def score(rgb, real, m, g_real):
        rgb_a, _ = align_shift(rgb, real, m, 6.0, grad_real=g_real)
        g = fit_gain(rgb_a, real, m)
        return psnr(np.clip(rgb_a * g, 0, 1), real, m)

    # the next frames are loaded and rendered while the threads score the earlier ones (2026-11-30); the scores
    # are taken in frame order, so the means are the same numbers (at most three frames' renders in memory)
    pending = deque()

    def take_oldest():
        for s, f in enumerate(pending.popleft()):
            per[s].append(f.result())

    try:
        for i in frames:
            view = ctx.view(i)
            real = ctx.image(i).astype(np.float32) / 255.0
            sil = ctx.silhouette(view, -3.0)
            m = sil & ~ctx.saturated((real * 255).astype(np.uint8))
            if m.sum() < 500:
                continue
            g_real = _grad(real)
            with torch.no_grad():
                rp = g7.render_parts(view, need_c1v)
                imgs = []
                for fd, b in settings:
                    rgb, alpha = g7.render_from(rp, fd, b)
                    rgb = rgb * alpha[..., None] + (1.0 - alpha[..., None]) * 0.5
                    imgs.append(rgb.cpu().numpy())
            pending.append([pool.submit(score, rgb, real, m, g_real) for rgb in imgs])
            while len(pending) > 3:
                take_oldest()
        while pending:
            take_oldest()
    finally:
        if pool is not None:
            pool.shutdown()
    return [round(float(np.mean(v)), 4) if v else None for v in per]


def turn_jump_gpu(c7, views) -> float:
    """``metrics.turn_jump_only(ctx, c7.render, views)`` with the renders and the step sizes on the GPU."""
    import torch

    from .metrics import _azimuth, turn_jumps

    ctx = c7.ctx
    g7 = GpuC7(c7)
    prev = None
    flick, flick_az = [], []
    with torch.no_grad():
        for v in views:
            rgb, _ = g7.render(v)
            sil = torch.from_numpy(ctx.silhouette(v, 0.0)).to(g7.dev)
            if prev is not None:
                m = sil & prev[1]
                if int(m.sum()) > 200:
                    flick.append(float(torch.abs(rgb - prev[0])[m].mean()))
                    flick_az.append(prev[2])
            prev = (rgb, sil, _azimuth(v.name))
    if not flick:
        return 0.0
    return float(turn_jumps(flick, flick_az).get("jump", 0.0))
