"""C1's face samples (``FaceSamples``) of one recording, written to an .npz, so that two code versions can
be compared exactly (the 2026-11-26 speed work: the occlusion check takes the samples' own ray hits,
the arrays are joined one at a time). Also the environment map's support counts (``envmap.support``)
of the samples' mirror directions.

    PYTHONPATH=<code dir> python scripts/timing/check_face_samples.py <run> <work dir> <out.npz> [--pass 0]
    python scripts/timing/check_face_samples.py --compare a.npz b.npz

The first form must run with the code version under test on PYTHONPATH (it prints which ``flawmap``
it imported) and its own, empty work dir (the decoded frames and the occlusion cache go there).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

FIELDS = ("uv", "d", "w", "y", "sat", "fid")


def make(run: Path, work: Path, out: Path, pass_index: int) -> None:
    import flawmap
    from flawmap.recon.candidates.plate_fit import FaceSamples
    from flawmap.recon.context import context_for_pass
    from flawmap.recon.envmap import support

    print(f"flawmap from {Path(flawmap.__file__).parent}")
    ctx = context_for_pass(run, pass_index, work)
    ctx.ensure_frames()
    t = time.perf_counter()
    s = FaceSamples(ctx, ctx.train_frames)
    print(f"FaceSamples: {len(s.fid)} pixels from {len(ctx.train_frames)} frames in {time.perf_counter() - t:.1f} s")
    arrays = {k: getattr(s, k) for k in FIELDS}
    arrays["support"] = support(s.w, s.fid, 32, 64)
    np.savez(out, **arrays)


def compare(a: Path, b: Path) -> int:
    """Field by field: the same bits, or (2026-11-30, the GPU samples) how many elements differ and by how much."""
    za, zb = np.load(a), np.load(b)
    ok = True
    for k in FIELDS + ("support",):
        x, y = za[k], zb[k]
        same = x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y)
        ok &= same
        note = ""
        if not same and x.shape == y.shape:
            xf, yf = x.astype(np.float64), y.astype(np.float64)
            diff = xf != yf
            note = (f"  {int(diff.sum())} of {diff.size} elements differ ({diff.mean():.2e}), "
                    f"max |diff| {float(np.abs(xf - yf).max()):.3g}")
        elif not same:
            note = f"  shapes {x.shape} vs {y.shape}"
        print(f"{k:8s} {str(x.shape):18s} {x.dtype}  {'same' if same else 'DIFFERENT'}{note}")
    print("ALL SAME" if ok else "DIFFERENT")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("args", nargs="+")
    ap.add_argument("--pass", dest="pass_index", type=int, default=0)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.compare:
        return compare(Path(a.args[0]), Path(a.args[1]))
    run, work, out = (Path(x) for x in a.args[:3])
    make(run, work, out, a.pass_index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
