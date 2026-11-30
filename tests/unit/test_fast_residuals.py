"""posenb (2026-11-30): the joint fit's compiled segment rows against the numpy segments, bit for bit."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from flawmap.anchor.register import MaskField, _project
from flawmap.geometry.camera import Camera
from flawmap.geometry.transforms import inv_T, make_T
from flawmap.poses import fast_residuals as fr

pytestmark = pytest.mark.skipif(not fr.available(), reason="needs numba")


def _setup(seed=0, n_views=6):
    rng = np.random.default_rng(seed)
    cams, Tcw, fields, data, mdata = {}, {}, {}, [], []
    for v in range(n_views):
        K = np.array([[1400.0 + 7 * v, 0, 959.3 + v], [0, 1400.0 + 7 * v, 719.6 - v], [0, 0, 1]])
        cams[v] = Camera(K, 1920, 1440)
        R = Rotation.from_rotvec(rng.normal(0, 0.2, 3)).as_matrix()
        Tcw[v] = make_T(R, [rng.normal(0, 20), rng.normal(0, 20), 300 + rng.normal(0, 30)])
        m = np.zeros((360, 480), bool)
        m[100:260, 120:380] = True
        m ^= rng.random(m.shape) < 0.01
        fields[v] = MaskField(m, 1920, 1440)
        n = [3, 25, 140][v % 3]
        X = rng.normal(0, 60, (n, 3))
        data.append((v, X, rng.normal(size=(n, 2)), rng.normal(900, 300, (n, 2))))
        mdata.append((v, rng.normal(0, 60, ([150, 5, 40][v % 3], 3))))
    return cams, Tcw, fields, data, mdata


def test_segment_rows_equal_numpy():
    cams, Tcw, fields, data, mdata = _setup()
    wm = 0.37
    T_wcad = make_T(Rotation.from_rotvec([0.1, -0.05, 0.7]).as_matrix(), [12.5, -3.25, 1.5])
    sc = np.array([1.0021, 0.9987, 1.13])
    ev = fr.SegmentEval(data, mdata, cams, fields, wm)
    for v in ev.views:
        ev.set_view(v, Tcw[v])
    out = np.full(int(ev.seg_off[-1]), np.nan)
    big = [k for k in range(len(ev.small)) if not ev.small[k]]
    ev.evaluate(big, T_wcad, sc, out)
    for k in big:
        a, b = ev.seg_off[k], ev.seg_off[k + 1]
        if k < len(data):
            i, X, n2, tgt = data[k]
            p, _ = _project(cams[i], Tcw[i], (X * sc) @ T_wcad[:3, :3].T + T_wcad[:3, 3])
            ref = np.einsum("ij,ij->i", p - tgt, n2)
        else:
            i, Xm = mdata[k - len(data)]
            p, _ = _project(cams[i], Tcw[i], (Xm * sc) @ T_wcad[:3, :3].T + T_wcad[:3, 3])
            ref = wm * fields[i](p)[0]
        assert np.array_equal(out[a:b], ref), (k, np.max(np.abs(out[a:b] - ref)))
    assert ev.small.any() and (~ev.small).sum() >= 6
