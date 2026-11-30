"""SAM 2 tracking with the per-frame image features kept (sam2feat) against the tracking without, on a
run's own keyframes: two rounds of prompts as the device locate makes them (2026-11-30). Prints the times
and whether the masks are the same; exit status 1 when they are not.

    python scripts/timing/check_sam2feat.py runs/t1129b_cc53 [n_frames]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from flawmap.recon.context import context_for_pass


def main():
    run = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 140
    ctx = context_for_pass(run, 0, Path(os.environ.get("TMPDIR", "/tmp")) / "sam2feat_check")
    ids = ctx.train_frames[:: max(1, len(ctx.train_frames) // n)][:n]
    frames = dict(ctx.full_frames(ids, 1.0))
    h, w = next(iter(frames.values())).shape[:2]
    from flawmap.segment import device_masks as dm

    # prompts: a central box on a few frames, then the same as masks (the locate's second round uses boxes)
    pids = ids[:: max(1, len(ids) // 5)][:5]
    box = {i: {"box": (w * 0.3, h * 0.3, w * 0.7, h * 0.7)} for i in pids}
    pts = {i: {"points": np.array([[w / 2, h / 2]]), "labels": np.array([1])} for i in pids}
    res, times = {}, {}
    os.environ["FLAWMAP_TRY"] = "sam2gpu"
    dm.track_device({i: frames[i] for i in ids[:8]}, {ids[0]: pts[ids[0]]}, log=lambda *_: None)     # model built and warm
    for name, try_ in (("plain", "sam2gpu"), ("features kept", "sam2gpu,sam2feat")) * 2:       # ABAB
        os.environ["FLAWMAP_TRY"] = try_
        dm.release()
        t = time.perf_counter()
        a = dm.track_device(frames, pts, log=lambda *_: None)
        t1 = time.perf_counter()
        b = dm.track_device(frames, box, log=lambda *_: None)
        t2 = time.perf_counter()
        dm.release()
        res[name] = (a, b)
        times.setdefault(name, []).append((t1 - t, t2 - t1))
    for name, ts in times.items():
        print(f"{name}: rounds 1 / 2 of tracking {len(frames)} frames: " + ", ".join(f"{x:.1f} / {y:.1f} s" for x, y in ts))
    bad = 0
    for k in range(2):
        A, B = res["plain"][k], res["features kept"][k]
        for i in A:
            if not np.array_equal(A[i], B.get(i)):
                bad += 1
    print("ALL SAME" if bad == 0 else f"{bad} masks differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
