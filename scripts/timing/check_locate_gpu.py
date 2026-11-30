"""The locate's GPU projections (locategpu) against numpy on a run's own frames and cameras (2026-11-30):
``footprint`` with masks made from the frames, and ``_hp_spread`` at a few heights. Prints the times and
any difference; exit status 1 on a difference.

    python scripts/timing/check_locate_gpu.py runs/t1129b_cc53
"""
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from flawmap.recon.context import context_for_pass


def main():
    run = Path(sys.argv[1])
    ctx = context_for_pass(run, 0, Path(os.environ.get("TMPDIR", "/tmp")) / "locate_check")
    ids = ctx.train_frames[:: max(1, len(ctx.train_frames) // 31)][:31]
    small, cams, Twc, masks = {}, {}, {}, {}
    for i, img in ctx.full_frames(ids, 0.5):
        small[i] = img
        cams[i] = ctx.camera(i).scaled(0.5)
        Twc[i] = ctx.T_cad_cam[i]                     # the plate's frame stands in for the world
        g = cv2.cvtColor(cv2.resize(img, (512, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        masks[i] = g > np.median(g)
    from flawmap.anchor import floor_outline, locate

    bad = 0
    res = {}
    os.environ["FLAWMAP_TRY"] = "locategpu"
    locate.footprint(masks, cams, Twc, 0.0, -230.0, 230.0, 0.5, 920)          # GPU kernels built and checked once
    floor_outline._hp_spread(small, cams, Twc, ids, 0.0, -230.0, 230.0, 1.0, 460, 1.0)
    for name, try_ in (("numpy", ""), ("gpu", "locategpu")):
        os.environ["FLAWMAP_TRY"] = try_
        t = time.perf_counter()
        fp = [locate.footprint(masks, cams, Twc, z, -230.0, 230.0, 0.5, 920) for z in (0.0, 3.5)]
        t_fp = time.perf_counter() - t
        t = time.perf_counter()
        hs = [floor_outline._hp_spread(small, cams, Twc, ids, z, -230.0, 230.0, 1.0, 460, 1.0) for z in (-6.0, 0.0, 2.0)]
        t_hs = time.perf_counter() - t
        res[name] = (fp, hs)
        print(f"{name}: footprint {t_fp / 2:.2f} s per call, _hp_spread {t_hs / 3:.2f} s per call")
    for k, (a, b) in enumerate(zip(res["numpy"][0], res["gpu"][0])):
        for x, y, what in ((a[0], b[0], "share"), (a[1], b[1], "seen")):
            if x.dtype != y.dtype or x.tobytes() != y.tobytes():
                bad += 1
                print(f"DIFF footprint {k} {what}: {np.sum(x != y)} cells, dtypes {x.dtype} {y.dtype}")
    for k, (a, b) in enumerate(zip(res["numpy"][1], res["gpu"][1])):
        same = a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True) and np.array_equal(np.isnan(a), np.isnan(b))
        if not same or a.tobytes() != b.tobytes():
            bad += 1
            print(f"DIFF _hp_spread {k}: {np.sum(~((a == b) | (np.isnan(a) & np.isnan(b))))} cells differ, finite {np.isfinite(a).sum()}")
    fin = int(np.isfinite(res["numpy"][1][1]).sum())
    print(f"seen cells {int((res['numpy'][0][0][1] > 0).sum())}, finite spread cells {fin}: {'ALL SAME' if bad == 0 else f'{bad} DIFFERENT'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
