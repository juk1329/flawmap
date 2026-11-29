"""A public video's frames and occlusion masks, read the old way (from the video's start per 24 frames
or per frame) and in one pass (FLAWMAP_SLOW=uco3dread off), compared array for array.

    python scripts/timing/check_uco3d_read.py <uco3d run, e.g. runs/uco3d_2712-37354-8763> [--n 40]

Each way writes its occlusion cache into its own scratch folder. Exit code 0 when equal.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def contexts(run: Path, out: Path):
    from flawmap.recon.context import Uco3dContext
    from flawmap.recon.service import service_split

    ctx = Uco3dContext.from_uco3d_run(run, out)
    # the service's split (validation blocks), as the realistic view uses
    ctx = Uco3dContext.from_uco3d_run(run, out, split=service_split(ctx.cap.timestamps))
    return ctx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    run = Path(a.run)
    tmp = Path(tempfile.mkdtemp(prefix="uco3dread_"))
    res = {}
    try:
        for mode in ("old", "new"):
            if mode == "old":
                os.environ["FLAWMAP_SLOW"] = "uco3dread"
            else:
                os.environ.pop("FLAWMAP_SLOW", None)
            ctx = contexts(run, tmp / mode)
            frames = sorted(set(ctx.train_frames) | set(ctx.val_frames))
            pick = frames[:: max(1, len(frames) // a.n)][: a.n]
            t = time.perf_counter()
            imgs = dict(ctx.full_frames(pick, scale=0.5))
            t_frames = time.perf_counter() - t
            t = time.perf_counter()
            occ = {i: ctx.occluded(i) for i in pick}
            t_occ = time.perf_counter() - t
            res[mode] = (imgs, occ, t_frames, t_occ)
            print(f"{mode}: {len(imgs)} frames in {t_frames:.1f} s, occlusion of {len(occ)} frames in {t_occ:.1f} s")
        same_f = all(np.array_equal(res["old"][0][i], res["new"][0][i]) for i in res["old"][0]) and res["old"][0].keys() == res["new"][0].keys()
        same_o = all(np.array_equal(res["old"][1][i], res["new"][1][i]) for i in res["old"][1])
        print(f"frames {'equal' if same_f else 'DIFFERENT'}, occlusion {'equal' if same_o else 'DIFFERENT'}")
        return 0 if (same_f and same_o) else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
