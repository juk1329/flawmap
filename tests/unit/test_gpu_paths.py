"""GPU versions of the realistic view's per-pixel work (2026-11-30) against the numpy code they stand in for.

``recon.gpu.GpuPlate.hits`` must match ``recon.render.PlateRaster.hits`` (the same rays, query and
expressions): the hit mask, charts and normals exactly, the float64 geometry to float rounding. Skipped
without CUDA."""
from __future__ import annotations

import numpy as np
import pytest

from flawmap.anchor.parametric import build_device_model
from flawmap.anchor.template import template_spec

from test_speed_exact import _views


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover
        return False


pytestmark = pytest.mark.skipif(not _cuda(), reason="needs CUDA")


def test_gpu_plate_hits_match_plate_raster():
    from flawmap.recon.context import View
    from flawmap.recon.gpu import GpuPlate
    from flawmap.recon.render import PlateRaster

    model = build_device_model(template_spec(163.4, 73.8, 8.6, 9.5, edge_radius=1.0))
    pr = PlateRaster(model)
    if pr.scene.backend != "warp":
        pytest.skip("warp not available")
    gp = GpuPlate(model)
    for cam, T in _views(4):
        c = cam.scaled(0.5)
        v = View(c.K, T, c.width, c.height)
        a = pr.hits(v)
        b = {k: t.cpu().numpy() for k, t in gp.hits(v.K, v.W, v.H, v.T_cad_cam).items()}
        assert np.array_equal(a.hit, b["hit"]) and a.hit.any()
        assert np.array_equal(a.chart, b["chart"])
        m = a.hit
        assert np.array_equal(a.normal[m], b["normal"][m])
        # float64: equal up to the last bits of the 3 x 3 products (BLAS may fuse multiply-adds)
        for k, ref in (("uv", a.uv), ("point", a.point), ("to_cam", a.to_cam)):
            err = np.abs(ref[m] - b[k][m]).max()
            assert err < 1e-9, (k, err)
        # what the face samples store: float32 chart coordinates the same in all but a few pixels
        same = (a.uv[m].astype(np.float32) == b["uv"][m].astype(np.float32)).all(1).mean()
        assert same > 0.999, same


def test_f64_to_f16_matches_numpy():
    import torch

    from flawmap.utils.gpu import f64_to_f16

    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(-1, 1, 2_000_000), rng.uniform(0.15, 1.0, 1_000_000),
                        # values next to float16 midpoints, where rounding through float32 goes wrong
                        (np.arange(1, 20000) * 2.0 ** -11 + 2.0 ** -12) * (1 + rng.uniform(-1e-9, 1e-9, 19999))])
    ref = x.astype(np.float16)
    got = f64_to_f16(torch.from_numpy(x).cuda()).cpu().numpy()
    assert np.array_equal(ref.view(np.uint16), got.view(np.uint16))
    naive = torch.from_numpy(x).cuda().to(torch.float16).cpu().numpy()
    assert not np.array_equal(ref.view(np.uint16), naive.view(np.uint16))   # the case the helper exists for


def test_fuse_gpu_equals_fuse():
    from flawmap.texture.decompose import fuse
    from flawmap.texture.gpu_fuse import fuse_gpu

    rng = np.random.default_rng(1)
    B, N = 24, 30_000
    # a surface colour seen in most bins, with reflections added in some and misaligned dark print in a few
    base = rng.integers(20, 200, (N, 3))
    samples = np.repeat(base[None], B, 0) + rng.integers(-3, 4, (B, N, 3))
    samples[rng.random((B, N)) < 0.25] += rng.integers(10, 60, 3)
    samples[rng.random((B, N)) < 0.05] -= 40
    samples = np.clip(samples, 0, 255).astype(np.uint8)
    have = rng.random((B, N)) < 0.6
    res = np.where(have, rng.uniform(0.08, 0.5, (B, N)), np.inf).astype(np.float32)
    weight = rng.uniform(0.5, 1.0, (B, N)).astype(np.float32)
    for wgt in (None, weight):
        a = fuse(samples, res, have, weight=wgt)
        b = fuse_gpu(samples, res, have, weight=wgt)
        for k in ("diffuse", "spec_max", "spec_mean", "n_bins"):
            assert np.array_equal(a[k], b[k]), k
        assert np.array_equal(a["excess"].view(np.uint16), b["excess"].view(np.uint16))


def test_compute_stats_gpu_equals_numpy(monkeypatch):
    from flawmap.surface.gpu_samples import compute_stats_gpu
    from flawmap.surface.maps import ChartMaps, ViewSamples, compute_stats

    monkeypatch.setenv("FLAWMAP_SLOW", "gpusort,statsgpu")     # the numpy reference: numpy statistics, numpy sorts
    rng = np.random.default_rng(2)
    V, N = 37, 50_000
    rgb = rng.integers(0, 256, (V, N, 3)).astype(np.uint8)
    cos = np.where(rng.random((V, N)) < 0.6, rng.uniform(0.0, 1.0, (V, N)), 0.0).astype(np.float16)
    a = compute_stats(ChartMaps(None, ViewSamples(list(range(V)), rgb, cos)))
    b = compute_stats_gpu(ChartMaps(None, ViewSamples(list(range(V)), rgb, cos)))
    c = compute_stats_gpu(ChartMaps(None, ViewSamples(list(range(V)), rgb, cos)), chunk=7_000)   # many small chunks
    for k in ("n_seen", "n_good", "med_lab", "med_rgb", "low_L", "high_L"):
        assert np.array_equal(a[k], b[k], equal_nan=True), k
        assert np.array_equal(a[k], c[k], equal_nan=True), k


def test_silhouette_points_many_equals_per_view(monkeypatch):
    """silbatch / hitgpu (2026-11-30): the batched silhouettes are the per-view ones, bit for bit."""
    from flawmap.anchor import register
    from flawmap.surface.raycast import RaycastScene

    model = build_device_model(template_spec(163.4, 73.8, 8.6, 9.5, edge_radius=1.0))
    scene = RaycastScene(model.mesh, None)
    if scene.backend != "warp":
        pytest.skip("warp not available")
    items = [(cam, T) for cam, T in _views(5)]          # the scene sits at the identity: T_cad_cam = T_world_cam
    monkeypatch.setenv("FLAWMAP_SLOW", "silbatch,hitgpu")
    old = [register.silhouette_points(scene, c, T) for c, T in items]
    monkeypatch.setenv("FLAWMAP_SLOW", "")
    new = register.silhouette_points_many(scene, items)
    assert sum(len(x) for x, _ in old) > 500
    for (Xa, na), (Xb, nb) in zip(old, new):
        assert Xa.tobytes() == Xb.tobytes() and na.tobytes() == nb.tobytes()


def test_exact_gpu_products_equal_numpy():
    from flawmap.utils import exact_gpu

    if not exact_gpu.ready():
        pytest.skip("Triton kernels do not reproduce this BLAS")
    import torch

    rng = np.random.default_rng(7)
    for n in (1, 2, 7, 8, 9, 1025, 100_000):
        P = rng.normal(0, 500, (n, 3))
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        t = rng.normal(0, 50, 3)
        a = exact_gpu.rows_affine3(torch.from_numpy(P).cuda(), R.T, t).cpu().numpy()
        assert a.tobytes() == (P @ R.T + t).tobytes()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        Ph = np.stack([P[:, 0], P[:, 1], P[:, 2], np.ones(n)])
        b = exact_gpu.left4(T, torch.from_numpy(Ph).cuda()).cpu().numpy()
        assert b.tobytes() == np.ascontiguousarray((T @ Ph)[:3]).tobytes()


def test_locate_gpu_equals_numpy(monkeypatch):
    """locategpu (2026-11-30): footprint and the plane's high-pass spread, the same arrays."""
    from flawmap.anchor import floor_outline, locate
    from flawmap.utils import exact_gpu

    if not exact_gpu.ready():
        pytest.skip("Triton kernels do not reproduce this BLAS")
    rng = np.random.default_rng(11)
    views = _views(6)
    cams = {k: c.scaled(0.5) for k, (c, _) in enumerate(views)}
    Twc = {k: T for k, (_, T) in enumerate(views)}
    frames = {k: rng.integers(0, 256, (720, 960, 3), dtype=np.uint8) for k in cams}
    masks = {k: rng.random((384, 512)) > 0.4 for k in cams}
    out = {}
    for name, slow in (("numpy", "locategpu"), ("gpu", "")):
        monkeypatch.setenv("FLAWMAP_SLOW", slow)
        fp = locate.footprint(masks, cams, Twc, 2.0, -120.0, 120.0, 0.5, 480)
        hs = floor_outline._hp_spread(frames, cams, Twc, sorted(cams), 1.0, -120.0, 120.0, 1.0, 240, 1.0)
        out[name] = (fp, hs)
    (sa, na), ha = out["numpy"]
    (sb, nb), hb = out["gpu"]
    assert (na > 0).sum() > 1000 and np.isfinite(ha).sum() > 1000
    assert sa.tobytes() == sb.tobytes() and na.tobytes() == nb.tobytes()
    assert ha.tobytes() == hb.tobytes()


def test_rounded_rect_fit_box_equals_full(monkeypatch):
    """rrbox (2026-11-30): the fit counted inside the rectangle's square is the fit over the whole grid."""
    from flawmap.anchor.floor_outline import _fit_rounded_rect, _rr_mask

    rng = np.random.default_rng(5)
    mask = _rr_mask((400, 400), 210.3, 188.9, 17.0, 230.0, 110.0, 14.0)
    mask ^= rng.random(mask.shape) < 0.03
    p0 = {"cx": 200.0, "cy": 200.0, "ang": 10.0, "L": 200.0, "W": 120.0, "r": 10.0}
    monkeypatch.setenv("FLAWMAP_SLOW", "rrbox")
    a = _fit_rounded_rect(mask, p0)
    monkeypatch.setenv("FLAWMAP_SLOW", "")
    b = _fit_rounded_rect(mask, p0)
    assert a == b


def test_cast_hit_gpu_rays_equal_numpy_rays(monkeypatch):
    """hitgpu (2026-11-30): the mask cast with its rays made on the GPU is the numpy-rayed cast, bit for bit."""
    from flawmap.surface.raycast import RaycastScene
    from flawmap.utils import exact_gpu

    if not exact_gpu.ready():
        pytest.skip("Triton kernels do not reproduce this BLAS")
    model = build_device_model(template_spec(163.4, 73.8, 8.6, 9.5, edge_radius=1.0))
    scene = RaycastScene(model.mesh, None)
    if scene.backend != "warp":
        pytest.skip("warp not available")
    for cam, T in _views(6):
        for scale, step in ((0.5, 1), (0.25, 1), (1.0, 2)):
            c = cam.scaled(scale)
            monkeypatch.setenv("FLAWMAP_SLOW", "hitgpu")
            a = scene.cast_hit(c, T, step=step)
            monkeypatch.setenv("FLAWMAP_SLOW", "")
            b = scene.cast_hit(c, T, step=step)
            assert a.sum() > 1000 and a.shape == b.shape and np.array_equal(a, b)


def test_ransac_threads_equal_loop(monkeypatch):
    """ransacthreads (2026-11-30): the threaded plane searches give the loop's planes, bit for bit."""
    from flawmap.anchor import locate, placement

    rng = np.random.default_rng(5)
    X = np.concatenate([np.c_[rng.uniform(-300, 300, (30000, 2)), rng.normal(0, 1.2, 30000)],
                        rng.uniform(-300, 300, (9000, 3))])
    out = {}
    for slow in ("ransacthreads", ""):
        monkeypatch.setenv("FLAWMAP_SLOW", slow)
        out[slow] = placement._ransac_plane(X)
    (n0, d0, i0), (n1, d1, i1) = out["ransacthreads"], out[""]
    assert n0.tobytes() == n1.tobytes() and d0 == d1 and np.array_equal(i0, i1)

    P = X + np.r_[0.0, 0.0, -400.0]
    monkeypatch.setattr(locate, "lidar_points", lambda cap, ids, T: P)
    T = {0: np.eye(4)}
    res = {}
    for slow in ("ransacthreads", ""):
        monkeypatch.setenv("FLAWMAP_SLOW", slow)
        res[slow] = locate.floor_plane(None, [0], T, np.zeros(2))
    a, b = res["ransacthreads"], res[""]
    assert a is not None and a["normal"].tobytes() == b["normal"].tobytes() and a["z"] == b["z"]
    assert a["inlier_share"] == b["inlier_share"] and a["rms_mm"] == b["rms_mm"]


def test_grad_cache_equal(monkeypatch):
    """gradcache (2026-11-30): a kept frame gradient is the one computed afresh, and cannot be written."""
    from flawmap.anchor import register

    rng = np.random.default_rng(2)
    img = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    monkeypatch.setenv("FLAWMAP_SLOW", "gradcache")
    gx0, gy0 = register._grad(img)
    monkeypatch.setenv("FLAWMAP_SLOW", "")
    register.release_grads()
    a = register._grad(img)
    b = register._grad(img)
    assert a[0] is b[0] and a[1] is b[1]
    assert gx0.tobytes() == b[0].tobytes() and gy0.tobytes() == b[1].tobytes()
    assert not b[0].flags.writeable
    other = img.copy()
    c = register._grad(other)                        # another array: computed for itself
    assert c[0] is not b[0] and c[0].tobytes() == b[0].tobytes()
    register.release_grads()


def test_lsq_qr_route_same_singular_values():
    """lsqqr (2026-11-30): the QR route gives gesdd's singular values and right vectors bit for bit, U^T f to rounding,
    and only inside ``qr_svd()``."""
    import scipy.linalg as sl
    import scipy.optimize._lsq.trf as trf
    from flawmap.poses.lsq_qr import qr_svd

    rng = np.random.default_rng(4)
    J = rng.normal(size=(3000, 40)) * np.logspace(0, -6, 40)
    J[:, 7] = 0.0                                          # an unobserved parameter
    f = rng.normal(size=3000)
    U, s, Vt = sl.svd(J, full_matrices=False)
    with qr_svd():
        U2, s2, Vt2 = trf.svd(J, full_matrices=False)
    assert s.tobytes() == s2.tobytes() and Vt.tobytes() == Vt2.tobytes()
    assert np.allclose(U.T.dot(f), U2.T.dot(f), rtol=0, atol=1e-12)
    U3, _, _ = trf.svd(J, full_matrices=False)              # outside: scipy's own
    assert isinstance(U3, np.ndarray)
