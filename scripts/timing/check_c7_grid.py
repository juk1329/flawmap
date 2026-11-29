"""C7's choice of settings, old loop against the frame-first one, on a fitted C7 that stays fixed.

    python scripts/timing/check_c7_grid.py <run with a kept realistic/ work folder> [--pass 0] [--frames 6]

The run must come from `flawmap realistic <run> --keep-work` (the C1 and C7 artifacts stay in
<run>/realistic/<recording>/). The frozen C7 is loaded once; then
  1. render(view) and render_from(render_parts(view), fade, beta) are compared pixel for pixel for
     every setting on the first frames, and
  2. the old grid (heldout_scores per setting) and grid_psnr_g on the same validation frames give the
     same list of scores (exact float equality).
Prints the times of both. Exit code 0 when everything is equal.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--pass", dest="pass_index", type=int, default=0)
    ap.add_argument("--frames", type=int, default=6, help="validation frames compared (0 = all)")
    a = ap.parse_args()
    from flawmap.recon.candidates.c2_ulr import views_for_sep
    from flawmap.recon.candidates.c7_hybrid import BETAS, FADES, C7Hybrid
    from flawmap.recon.context import context_for_pass
    from flawmap.recon.metrics import heldout_scores

    run = Path(a.run)
    ctx = context_for_pass(run, a.pass_index, run / "realistic")
    ctx.ensure_frames()
    cand = C7Hybrid(ctx)
    if not (cand.art / "views.json").exists():
        print(f"no fitted C7 in {cand.art}")
        return 2
    cand.load()
    info = json.loads((cand.art / "views.json").read_text())
    quality = [m.get("valid", 1.0) for m in info["views"]]
    cand.active, cand.fixed = views_for_sep(cand.vdirs, cand.cover, quality, 0.0)
    frames = ctx.val_frames if a.frames <= 0 else ctx.val_frames[: a.frames]
    settings = [(fd, b) for fd in FADES for b in BETAS]
    ok = True
    # 1. renders
    for i in frames[:2]:
        view = ctx.view(i)
        rp = cand.render_parts(view, need_c1v=True)
        for fd, b in settings:
            cand.fade, cand.beta = fd, b
            r_old, a_old = cand.render(view)
            r_new, a_new = cand.render_from(rp, fd, b)
            same = np.array_equal(r_old, r_new) and np.array_equal(a_old, a_new)
            ok &= same
            if not same:
                print(f"frame {i} fade {fd} beta {b}: render differs, max |diff| {np.abs(r_old - r_new).max()}")
    print(f"renders: {'equal' if ok else 'DIFFERENT'} ({len(frames[:2])} frames x {len(settings)} settings)")
    # 2. the grid
    t = time.perf_counter()
    old = []
    for fd, b in settings:
        cand.fade, cand.beta = fd, b
        old.append(heldout_scores(ctx, cand.render, frames=frames).get("psnr_g"))
    t_old = time.perf_counter() - t
    t = time.perf_counter()
    new = cand.grid_psnr_g(settings, frames)
    t_new = time.perf_counter() - t
    same = old == new
    ok &= same
    print(f"grid on {len(frames)} frames: {'equal' if same else 'DIFFERENT'}; old {t_old:.1f} s, new {t_new:.1f} s")
    for (fd, b), x, y in zip(settings, old, new):
        print(f"  fade {fd} beta {b}: {x} {y}{'' if x == y else '  <-- differs'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
