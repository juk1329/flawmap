"""silhouette_points_many (silbatch) and the GPU-made mask rays (hitgpu) against the per-view silhouette
points of the old code, on a run's own model and cameras (2026-11-30). Prints the time of both and any
difference; exit status 1 on a difference.

    python scripts/timing/check_silbatch.py runs/t1129b_cc53 [n_views]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from flawmap.recon.context import context_for_pass
from flawmap.surface.raycast import RaycastScene


def main():
    run = Path(sys.argv[1])
    n_views = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    ctx = context_for_pass(run, 0, Path(os.environ.get("TMPDIR", "/tmp")) / "silbatch_check")
    views = ctx.train_frames[:: max(1, len(ctx.train_frames) // n_views)][:n_views]
    rng = np.random.default_rng(0)
    items = []
    for i in views:
        T = ctx.T_cad_cam[i].copy()
        items.append((ctx.camera(i), T))
        # and a perturbed pose, as in the fits' rounds
        Tp = T.copy()
        Tp[:3, 3] += rng.normal(0, 0.5, 3)
        items.append((ctx.camera(i), Tp))
    from flawmap.anchor import register
    os.environ["FLAWMAP_SLOW"] = "silbatch,hitgpu"
    scene = RaycastScene(ctx.model.mesh, None)
    register.silhouette_points(scene, *items[0])
    t = time.perf_counter()
    old = [register.silhouette_points(scene, c, T) for c, T in items]
    t_old = time.perf_counter() - t
    old1 = [register.silhouette_points(scene, c, T, every=1) for c, T in items[:6]]
    os.environ["FLAWMAP_SLOW"] = ""
    register.silhouette_points_many(scene, items[:2])
    t = time.perf_counter()
    new = register.silhouette_points_many(scene, items)
    t_new = time.perf_counter() - t
    new1 = register.silhouette_points_many(scene, items[:6], every=1)
    single = [register.silhouette_points(scene, c, T) for c, T in items[:6]]
    bad = 0
    for name, a_list, b_list in (("many", old, new), ("many every=1", old1, new1), ("single, switches on", old[:6], single)):
        for k, ((Xa, na), (Xb, nb)) in enumerate(zip(a_list, b_list)):
            same = Xa.shape == Xb.shape and na.shape == nb.shape and Xa.tobytes() == Xb.tobytes() and na.tobytes() == nb.tobytes()
            if not same:
                bad += 1
                print(f"DIFF {name} item {k}: {Xa.shape} vs {Xb.shape}")
    pts = sum(len(x) for x, _ in old)
    print(f"{len(items)} views, {pts} points: per view {t_old:.2f} s, batched {t_new:.2f} s; "
          f"{'ALL SAME' if bad == 0 else f'{bad} DIFFERENT'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
