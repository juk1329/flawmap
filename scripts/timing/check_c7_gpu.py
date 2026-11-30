"""C7's renders on the GPU (``recon.gpu_c7``) against the numpy renders they stand in for (2026-11-30).

    python scripts/timing/check_c7_gpu.py <finished run with a kept realistic work folder> <work copy> [--frames 6] [--turn 60]

On a copy of the run's kept ``realistic/`` folder (``flawmap realistic --keep-work``): for some validation
frames, every setting's render by both paths (largest pixel difference, share of pixels that differ) and
its gain-fitted PSNR (the number the choice reads); then turntable views by both paths and the jump over
them. Prints the seconds of each path. Nothing of the run is changed.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("work")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--turn", type=int, default=60)
    a = ap.parse_args()
    run, work = Path(a.run), Path(a.work)
    if not work.exists():
        shutil.copytree(run / "realistic", work)
    import torch

    from flawmap.recon.candidates.c7_hybrid import BETAS, FADES, C7Hybrid
    from flawmap.recon.context import context_for_pass
    from flawmap.recon.gpu_c7 import GpuC7
    from flawmap.recon.metrics import _grad, align_shift, fit_gain, psnr
    from flawmap.recon.stress import stress_views

    ctx = context_for_pass(run, 0, work)
    ctx.ensure_frames()
    c7 = C7Hybrid(ctx)
    c7.load()
    g7 = GpuC7(c7)
    settings = [(fd, b) for fd in FADES for b in BETAS]
    t_cpu = t_gpu = 0.0
    dmax, dshare, dpsnr = 0.0, [], []
    for i in ctx.val_frames[: a.frames]:
        view = ctx.view(i)
        real = ctx.image(i).astype(np.float32) / 255.0
        m = ctx.silhouette(view, -3.0) & ~ctx.saturated((real * 255).astype(np.uint8))
        g_real = _grad(real)
        t = time.perf_counter()
        rp = c7.render_parts(view, True)
        cpu = [c7.render_from(rp, fd, b) for fd, b in settings]
        t_cpu += time.perf_counter() - t
        t = time.perf_counter()
        with torch.no_grad():
            rq = g7.render_parts(view, True)
            gpu = [tuple(x.cpu().numpy() for x in g7.render_from(rq, fd, b)) for fd, b in settings]
        t_gpu += time.perf_counter() - t
        for (rc, ac), (rg, ag) in zip(cpu, gpu):
            assert np.array_equal(ac, ag), "alpha differs"
            d = np.abs(rc - rg)
            dmax = max(dmax, float(d.max()))
            dshare.append(float((d > 0).any(-1).mean()))
            sc = []
            for rgb, alpha in ((rc, ac), (rg, ag)):
                img = rgb * alpha[..., None] + (1.0 - alpha[..., None]) * 0.5
                ra, _ = align_shift(img, real, m, 6.0, grad_real=g_real)
                sc.append(psnr(np.clip(ra * fit_gain(ra, real, m), 0, 1), real, m))
            dpsnr.append(abs(sc[0] - sc[1]))
    n = max(1, min(a.frames, len(ctx.val_frames)))
    print(f"settings grid, {n} frames x {len(settings)} settings: render numpy {t_cpu / n:.3f} s / GPU {t_gpu / n:.3f} s per frame")
    print(f"  largest pixel difference {dmax:.2e}, pixels differing {np.mean(dshare):.2e}, |delta psnr_g| max {max(dpsnr):.2e} dB")
    views = [v for v in stress_views(ctx.model, ctx.face) if v.name.split()[0] == "turn30"][: a.turn]
    t = time.perf_counter()
    rc = [c7.render(v)[0] for v in views]
    t_c = (time.perf_counter() - t) / len(views)
    t = time.perf_counter()
    with torch.no_grad():
        rg = [g7.render(v)[0].cpu().numpy() for v in views]
    t_g = (time.perf_counter() - t) / len(views)
    tmax = max(float(np.abs(x - y).max()) for x, y in zip(rc, rg))
    print(f"turntable, {len(views)} views: numpy {t_c:.3f} s / GPU {t_g:.3f} s per view; largest pixel difference {tmax:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
