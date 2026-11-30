"""The inspection's colour samples on the GPU (``surface.gpu_samples``) against ``surface.maps.collect_samples``
(2026-11-30), on a finished run's keyframes and poses.

    python scripts/timing/check_samples_gpu.py <run> --pass back=<Stray folder> [--pass screen=...] [--mask]

For each pass and chart: both paths on the same keyframes (``--mask``: with a device mask per frame, here a
brightness threshold, to exercise the mask test), the share of samples that differ, and then the per-texel
statistics (``compute_stats``) of both. Prints the seconds of each path. Nothing of the run is changed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--pass", dest="passes", action="append", required=True)
    ap.add_argument("--mask", action="store_true")
    a = ap.parse_args()
    from flawmap.anchor.template import model_of_run
    from flawmap.geometry.transforms import inv_T
    from flawmap.io.stray import iter_frames, read_stray
    from flawmap.surface.gpu_samples import collect_samples_gpu
    from flawmap.surface.maps import ChartMaps, chart_geometry, collect_samples, compute_stats
    from flawmap.utils.io import read_json

    run = Path(a.run)
    rep = read_json(run / "run.json")
    model = model_of_run(rep)
    worst = 0.0
    for spec in a.passes:
        name, _, root = spec.partition("=")
        root = Path(root)
        pr = read_json(run / "passes" / name / "poses.json")
        key_T = {int(k): np.asarray(v["T_world_cam"]) for k, v in pr["poses"].items()}
        T_wcad = np.asarray(read_json(run / "passes" / name / "registration.json")["T_world_cad"])
        cap = read_stray(root)
        fr = dict(iter_frames(root / "rgb.mp4", sorted(key_T)))
        cams = {i: cap.camera(i) for i in fr}
        Tcad = {i: inv_T(T_wcad) @ key_T[i] for i in fr}
        masks = {i: (img[::4, ::4].mean(-1) > 35) for i, img in fr.items()} if a.mask else None
        geoms = {c: chart_geometry(model, c) for c in ("screen", "back", "frame")}
        t = time.perf_counter()
        A = collect_samples(model, geoms, fr, cams, Tcad, np.eye(4), masks=masks)
        t_cpu = time.perf_counter() - t
        t = time.perf_counter()
        B = collect_samples_gpu(model, geoms, fr, cams, Tcad, np.eye(4), masks=masks)
        t_gpu = time.perf_counter() - t
        print(f"[{name}] {len(fr)} keyframes: numpy {t_cpu:.1f} s, GPU {t_gpu:.1f} s")
        for c in geoms:
            ra, rb = A[c].samples.rgb, B[c].samples.rgb
            ca, cb = A[c].samples.cos, B[c].samples.cos
            d_rgb = float((ra != rb).any(-1).mean())
            d_cos = float((ca.view(np.uint16) != cb.view(np.uint16)).mean())
            vis = float((ca > 0).mean())
            worst = max(worst, d_rgb, d_cos)
            sa, sb = compute_stats(ChartMaps(A[c].geom, A[c].samples)), compute_stats(ChartMaps(B[c].geom, B[c].samples))
            d_med = float(np.nanmax(np.abs(np.nan_to_num(sa["med_rgb"]) - np.nan_to_num(sb["med_rgb"]))))
            print(f"  {c:6s} visible {vis:.3f}; samples differing: rgb {d_rgb:.2e}, cos {d_cos:.2e}; "
                  f"median colour max |diff| {d_med:.3g}; n_good same {np.array_equal(sa['n_good'], sb['n_good'])}")
        del fr, A, B
    print("ALL SAME" if worst == 0 else f"largest share differing {worst:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
