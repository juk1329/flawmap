"""The speed changes of 2026-11-26 must give the same results bit for bit as the code they replace.

Each test runs the old expression and the new one on the same inputs and compares with
``np.array_equal`` (no tolerance)."""
from __future__ import annotations

import numpy as np
import pytest

from flawmap.anchor.parametric import build_device_model
from flawmap.anchor.template import template_spec
from flawmap.geometry.camera import Camera
from flawmap.geometry.transforms import make_T
from flawmap.surface.raycast import RaycastScene


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """OpenCV camera (z forward, y down) at ``eye`` looking at ``target``."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return make_T(np.stack([x, y, z], 1), eye)


def _views(n: int = 6, seed: int = 3):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        az, el, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.3, 1.4), rng.uniform(250, 400)
        eye = r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        K = np.array([[1430.0 + 3 * k, 0, 958.4 + k], [0, 1430.0 + 3 * k, 719.2 - k], [0, 0, 1]])
        out.append((Camera(K, 1920, 1440), _look_at(eye, rng.normal(0, 10, 3))))
    return out


@pytest.mark.parametrize("backend", ["embree", "warp"])
def test_cast_hit_equals_cast(backend):
    model = build_device_model(template_spec(163.4, 73.8, 8.6, 9.5, edge_radius=1.0))
    try:
        scene = RaycastScene(model.mesh, None, backend=backend)
    except Exception as e:  # pragma: no cover - no GPU
        pytest.skip(f"{backend}: {e}")
    if scene.backend != backend:
        pytest.skip(f"{backend} not available")
    for cam, T in _views():
        for scale in (0.5, 0.25):
            c = cam.scaled(scale)
            old = scene.cast(c, T, step=1).hit
            new = scene.cast_hit(c, T, step=1)
            assert old.shape == new.shape and old.any()
            assert np.array_equal(old, new)


def _cast_reference(scene: RaycastScene, cam: Camera, T_world_cam: np.ndarray, step: int = 1):
    """``RaycastScene.cast`` as it was before 2026-11-26 (the whole pixel grid, np.linalg.norm)."""
    us, vs = cam.pixel_grid(step)
    shape = us.shape
    d_cam = cam.ray_dirs_cam(us.ravel(), vs.ravel())
    norm = np.linalg.norm(d_cam, axis=1)
    d_w = (d_cam / norm[:, None]) @ np.asarray(T_world_cam)[:3, :3].T
    o_w = np.broadcast_to(np.asarray(T_world_cam)[:3, 3], d_w.shape)
    t, prim, puv, hit = scene._cast(o_w, d_w)
    face = np.where(hit, prim, -1)
    depth = np.where(hit, t / norm, 0.0)
    n_w = scene.face_normals_obj[np.where(hit, prim, 0)] @ scene.T_world_obj[:3, :3].T
    cosv = np.where(hit, np.abs(np.einsum("ij,ij->i", n_w, d_w)), 0.0)
    p_w = o_w + d_w * np.where(hit, t, 0.0)[:, None]
    R, tt = scene.T_world_obj[:3, :3], scene.T_world_obj[:3, 3]
    p_obj = (p_w - tt) @ R
    return (us, vs, face.reshape(shape), depth.reshape(shape).astype(np.float32), puv.reshape(shape + (2,)),
            cosv.reshape(shape).astype(np.float32), p_obj.reshape(shape + (3,)))


@pytest.mark.parametrize("backend", ["embree", "warp"])
def test_cast_equals_reference(backend):
    model = build_device_model(template_spec(281.8, 215.2, 5.1, 11.0, edge_radius=1.0))
    T_obj = make_T(np.eye(3), np.array([3.0, -2.0, 1.5]))
    try:
        scene = RaycastScene(model.mesh, T_obj, backend=backend)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{backend}: {e}")
    if scene.backend != backend:
        pytest.skip(f"{backend} not available")
    for cam, T in _views(4, seed=7):
        for scale, step in ((0.25, 1), (0.5, 2), (1.0 / 6, 1)):
            c = cam.scaled(scale)
            ref = _cast_reference(scene, c, T, step)
            h = scene.cast(c, T, step=step)
            for a, b in zip(ref, (h.u, h.v, h.face, h.depth, h.bary, h.cos, h.point)):
                assert a.shape == b.shape and np.array_equal(a, b)


def test_unit_rays_equal_numpy_norm():
    from flawmap.surface.raycast import unit_rays

    rng = np.random.default_rng(11)
    for _ in range(60):
        f = rng.uniform(200, 1600)
        K = np.array([[f, 0, rng.uniform(100, 1100)], [0, f * rng.uniform(0.998, 1.002), rng.uniform(100, 800)], [0, 0, 1]])
        cam = Camera(K, int(rng.integers(320, 1921)), int(rng.integers(240, 1441)))
        step = int(rng.choice([1, 2, 3, 4]))
        us, vs = cam.pixel_grid(step)
        d_cam = cam.ray_dirs_cam(us.ravel(), vs.ravel())
        norm = np.linalg.norm(d_cam, axis=1)
        d, shape, n = unit_rays(cam, step)
        assert shape == us.shape
        assert np.array_equal(n, norm) and np.array_equal(d, d_cam / norm[:, None])


def test_env_support_bincount_equals_unique(monkeypatch):
    from flawmap.recon import envmap

    rng = np.random.default_rng(5)
    n = 400_000
    w = rng.normal(size=(n, 3)).astype(np.float32)
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    fid = np.sort(rng.integers(0, 37, n)).astype(np.int32)
    new = envmap.support(w, fid, 32, 64)
    monkeypatch.setenv("FLAWMAP_SLOW", "envcount")
    old = envmap.support(w, fid, 32, 64)
    assert old.dtype == new.dtype and np.array_equal(old, new) and new.sum() > 0


def test_turn_jump_only_equals_stress_scores():
    from flawmap.recon.metrics import stress_scores, turn_jump_only

    class Ctx:
        def silhouette(self, v, grow, visible=True):
            m = np.zeros((48, 64), bool)
            m[8 + int(grow):40 - int(grow), 10:54] = True
            return m

    class V:
        def __init__(self, az):
            self.name = f"turn30 el30 az{az}"

    rng = np.random.default_rng(2)
    imgs = [rng.random((48, 64, 3)).astype(np.float32) * (1 + (k == 40) * 3) for k in range(90)]
    views = [V(k) for k in range(90)]
    render = lambda v: (imgs[int(v.name.split("az")[1])], np.ones((48, 64), np.float32))
    st = stress_scores(Ctx(), render, views, (np.full(3, -1.0), np.full(3, 2.0)))
    assert turn_jump_only(Ctx(), render, views) == float(st.get("flicker", {}).get("jump", 0.0)) > 1.0


def test_bilinear_gather_then_float_equals_float_then_gather(monkeypatch):
    from flawmap.surface.maps import _bilinear_rgb

    rng = np.random.default_rng(4)
    img = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    u = rng.uniform(-2, 322, 50_000)
    v = rng.uniform(-2, 242, 50_000)
    new = _bilinear_rgb(img, u, v)
    monkeypatch.setenv("FLAWMAP_SLOW", "gather8")
    old = _bilinear_rgb(img, u, v)
    assert new.dtype == old.dtype and np.array_equal(new, old)


def test_masked_percentiles_gpu_sort_equals_numpy(monkeypatch):
    from flawmap.surface.maps import masked_percentiles

    rng = np.random.default_rng(6)
    vals = rng.normal(50, 20, (90, 30_000)).astype(np.float32)
    vals[rng.random(vals.shape) < 0.05] = 12.5            # ties
    valid = rng.random(vals.shape) < 0.6
    new = masked_percentiles(vals, valid, (50, 25, 80))
    monkeypatch.setenv("FLAWMAP_SLOW", "gpusort")
    old = masked_percentiles(vals, valid, (50, 25, 80))
    for a, b in zip(old, new):
        assert np.array_equal(a, b, equal_nan=True)


def test_iter_frames_select_equals_full(tmp_path, monkeypatch):
    """decodesel (2026-11-30): frames read through ffmpeg's select filter are the full decode's, bit for bit."""
    import cv2

    from flawmap.io.stray import iter_frames

    v = tmp_path / "rgb.mp4"
    wr = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    rng = np.random.default_rng(0)
    for k in range(60):
        img = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        cv2.circle(img, (40 + 4 * k, 120), 30, (0, 200, 255), -1)
        wr.write(img)
    wr.release()
    idx = [0, 3, 7, 8, 30, 59, 75]
    for scale in (1.0, 0.5):
        monkeypatch.setenv("FLAWMAP_SLOW", "decodesel")
        a = dict(iter_frames(v, idx, scale))
        monkeypatch.setenv("FLAWMAP_SLOW", "")
        b = dict(iter_frames(v, idx, scale))
        assert sorted(a) == sorted(b) == [0, 3, 7, 8, 30, 59]
        assert all(np.array_equal(a[i], b[i]) for i in a)
