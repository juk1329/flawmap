"""The mesh prototype's device model keeps the plate model's chart conventions (shape.mesh_model)."""
from __future__ import annotations

import numpy as np
import pytest

from flawmap.anchor.parametric import CHARTS


def _tent(L=150.0, W=100.0, ridge=24.0, edge=10.0):
    """A closed 'tent' (an opened clamshell lying hinge up) in the device frame: two slopes meeting at a
    ridge along y, a flat bottom at z = -ridge/2. Convex, so its hull is the mesh (outward faces)."""
    import trimesh

    prof = np.array([[-W / 2, 0.0], [-W / 2, edge], [0.0, ridge], [W / 2, edge], [W / 2, 0.0]])
    v = np.array([[x, y, z - ridge / 2] for y in (-L / 2, L / 2) for x, z in prof])
    h = trimesh.convex.convex_hull(v)
    return np.asarray(h.vertices), np.asarray(h.faces)


def test_tent_charts_follow_plate_conventions():
    from flawmap.shape.mesh_model import model_from_mesh
    from flawmap.surface.maps import chart_geometry

    V, F = _tent()
    model = model_from_mesh(V, F)
    assert abs(model.spec.length - 150.0) < 1.0 and abs(model.spec.width - 100.0) < 1.0
    assert model.z_front - model.z_back == pytest.approx(24.0, abs=0.5)
    # every face's three vertices share its chart
    fc = model.vchart[model.mesh.faces]
    assert np.all(fc == fc[:, :1])
    top = chart_geometry(model, "screen", res=1.0)
    # the top chart sees both slopes: almost the whole 100 x 150 footprint
    assert top.valid.mean() > 0.9
    # a texel's chart coordinate matches where its ray hit: x = u - W/2, y = L/2 - v
    uv = top.uv_of(np.arange(len(top.point)))
    W2, L2 = model.spec.width / 2, model.spec.length / 2
    assert np.allclose(top.point[:, 0], uv[:, 0] - W2, atol=1e-6) and np.allclose(top.point[:, 1], L2 - uv[:, 1], atol=1e-6)
    # the hit heights follow the tent: 24 mm ridge at x = 0, 10 mm at the eaves
    mid = np.abs(top.point[:, 0]) < 1.0
    assert top.point[mid, 2].max() == pytest.approx(model.z_front, abs=0.6)
    # surface coordinates of hits agree with the chart's own grid (vertex uv interpolation)
    from flawmap.surface.raycast import RaycastScene

    sc = RaycastScene(model.mesh, None, backend="embree")
    o = np.column_stack([top.point[:, :2], np.full(len(top.point), model.z_front + 30.0)])
    d = np.tile([0.0, 0.0, -1.0], (len(o), 1))
    t, face, bary, hit = sc._cast(o, d)
    ch, suv = model.surface_coords(face[hit], bary[hit])
    assert np.all(ch == CHARTS.index("screen"))
    assert np.abs(suv - uv[hit]).max() < 1e-3


def test_band_and_back_charts_exist():
    from flawmap.shape.mesh_model import model_from_mesh
    from flawmap.surface.maps import chart_geometry

    V, F = _tent()
    model = model_from_mesh(V, F)
    back = chart_geometry(model, "back", res=1.0)
    assert back.valid.mean() > 0.9                       # the flat bottom
    band = chart_geometry(model, "frame", res=0.5)
    assert band.valid.mean() > 0.3                       # the vertical ends and side walls
    assert model.perimeter == pytest.approx(2 * (150.0 + 100.0), rel=0.03)
