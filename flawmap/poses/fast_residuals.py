"""The joint pose fit's per-point residuals compiled with numba, by numpy's own arithmetic (2026-11-30, ``posenb``).

``boardless.joint_fit`` evaluates its residual segments (one per view: edge points, and mask points) about
300,000 times in an iPad inspection, mostly for the columns of its Jacobian; each evaluation is a dozen small
numpy calls (some 60-120 us, nearly all call overhead). Here all rows of the segments asked for go through one
compiled loop, with the same operations in the same order:

- the two matrix products as numpy's BLAS computes them here (``utils.exact_gpu``: k order, fused
  multiply-adds), written with LLVM's ``fma`` intrinsic;
- the projection ``fx * x / z + cx``, the edge residual ``(u - tu) nu + (v - tv) nv`` (numpy's ``einsum``
  over two terms adds plain products, checked) and the mask field's bilinear lookup
  (``anchor.register._bilinear``: float32 samples times float64 weights, numpy's order) without contraction
  (numba does not contract ``a * b + c`` unless asked).

The per-view camera transforms (drift, ARKit pose, inverse) stay in the caller's numpy code. Segments of fewer
than eight rows go through numpy themselves (BLAS takes another path for a single row). Checked against the
numpy segments and against scipy's own Jacobian (``FLAWMAP_CHECK_JAC``).
"""
from __future__ import annotations

import numpy as np

try:
    from llvmlite import ir
    from numba import njit, types
    from numba.extending import intrinsic
except Exception:  # pragma: no cover - no numba
    njit = None

if njit is not None:
    @intrinsic
    def _fma(typingctx, a, b, c):
        sig = types.float64(types.float64, types.float64, types.float64)

        def codegen(context, builder, signature, args):
            d = ir.DoubleType()
            fn = builder.module.declare_intrinsic("llvm.fma", [d], ir.FunctionType(d, [d, d, d]))
            return builder.call(fn, args)

        return sig, codegen

    @njit(cache=True)
    def _rows(segs, seg_off, seg_kind, seg_view, X, n2, tgt, Mw, tw, sc, Tcw, cam, sd, sd_of_view, sxy, wm, out):
        for s in segs:
            v = seg_view[s]
            kind = seg_kind[s]
            fx, fy, cx, cy = cam[v, 0], cam[v, 1], cam[v, 2], cam[v, 3]
            for r in range(seg_off[s], seg_off[s + 1]):
                a0 = X[r, 0] * sc[0]
                a1 = X[r, 1] * sc[1]
                a2 = X[r, 2] * sc[2]
                # (X * sc) @ R_wcad.T + t_wcad, with Mw = R_wcad.T
                w0 = _fma(a2, Mw[2, 0], _fma(a1, Mw[1, 0], a0 * Mw[0, 0])) + tw[0]
                w1 = _fma(a2, Mw[2, 1], _fma(a1, Mw[1, 1], a0 * Mw[0, 1])) + tw[1]
                w2 = _fma(a2, Mw[2, 2], _fma(a1, Mw[1, 2], a0 * Mw[0, 2])) + tw[2]
                # Xw @ Tcw[:3, :3].T + Tcw[:3, 3]
                p0 = _fma(w2, Tcw[v, 0, 2], _fma(w1, Tcw[v, 0, 1], w0 * Tcw[v, 0, 0])) + Tcw[v, 0, 3]
                p1 = _fma(w2, Tcw[v, 1, 2], _fma(w1, Tcw[v, 1, 1], w0 * Tcw[v, 1, 0])) + Tcw[v, 1, 3]
                p2 = _fma(w2, Tcw[v, 2, 2], _fma(w1, Tcw[v, 2, 1], w0 * Tcw[v, 2, 0])) + Tcw[v, 2, 3]
                u = fx * p0 / p2 + cx
                q = fy * p1 / p2 + cy
                if kind == 0:
                    out[r] = (u - tgt[r, 0]) * n2[r, 0] + (q - tgt[r, 1]) * n2[r, 1]
                else:
                    m = sd_of_view[v]
                    sx, sy = sxy[v, 0], sxy[v, 1]
                    h, w = sd.shape[1], sd.shape[2]
                    x = (u + 0.5) * sx - 0.5
                    y = (q + 0.5) * sy - 0.5
                    # anchor.register._bilinear
                    x = min(max(x, 0.0), w - 1.001)
                    y = min(max(y, 0.0), h - 1.001)
                    x0, y0 = int(x), int(y)
                    fxx, fyy = x - x0, y - y0
                    val = (sd[m, y0, x0] * (1 - fxx) + sd[m, y0, x0 + 1] * fxx) * (1 - fyy) + \
                          (sd[m, y0 + 1, x0] * (1 - fxx) + sd[m, y0 + 1, x0 + 1] * fxx) * fyy
                    out[r] = wm * (val / sx)


class SegmentEval:
    """All segments of one joint-fit round, laid out once: ``evaluate`` fills the rows of the segments asked for.

    ``data``: [(view, X, n2, tgt)], ``mdata``: [(view, Xm)] in the round's order; ``fields``: view -> MaskField;
    ``cams``: view -> Camera. Segments of fewer than eight rows are left to the caller (``small``)."""

    def __init__(self, data, mdata, cams, fields, wm: float):
        segs = [(0, d[0], d[1], d[2], d[3]) for d in data] + [(1, d[0], d[1], None, None) for d in mdata]
        self.views = sorted({s[1] for s in segs})
        slot = {v: k for k, v in enumerate(self.views)}
        self.slot = slot
        n = [len(s[2]) for s in segs]
        self.seg_off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
        self.seg_kind = np.array([s[0] for s in segs], np.int64)
        self.seg_view = np.array([slot[s[1]] for s in segs], np.int64)
        self.small = np.array(n) < 8
        N = int(self.seg_off[-1])
        self.X = np.zeros((N, 3))
        self.n2 = np.zeros((N, 2))
        self.tgt = np.zeros((N, 2))
        for k, s in enumerate(segs):
            a, b = self.seg_off[k], self.seg_off[k + 1]
            self.X[a:b] = s[2]
            if s[0] == 0:
                self.n2[a:b], self.tgt[a:b] = s[3], s[4]
        self.cam = np.array([[cams[v].fx, cams[v].fy, cams[v].cx, cams[v].cy] for v in self.views], float)
        mviews = sorted({s[1] for s in segs if s[0] == 1})
        if mviews:
            shapes = {fields[v].sd.shape for v in mviews}
            if len(shapes) != 1:
                raise ValueError("mask fields of different sizes")
            self.sd = np.stack([fields[v].sd for v in mviews]).astype(np.float32)
        else:
            self.sd = np.zeros((1, 2, 2), np.float32)
        self.sd_of_view = np.array([mviews.index(v) if v in mviews else 0 for v in self.views], np.int64)
        self.sxy = np.array([[fields[v].sx, fields[v].sy] if v in fields else [1.0, 1.0] for v in self.views], float)
        self.wm = float(wm)
        self.Tcw = np.zeros((len(self.views), 3, 4))

    def set_view(self, view: int, Tcw: np.ndarray) -> None:
        self.Tcw[self.slot[view]] = Tcw[:3, :]

    def evaluate(self, segs, T_wcad: np.ndarray, sc: np.ndarray, out: np.ndarray) -> None:
        """Rows of ``segs`` (indices into the round's segments, none of them ``small``) into ``out``."""
        _rows(np.asarray(segs, np.int64), self.seg_off, self.seg_kind, self.seg_view, self.X, self.n2, self.tgt,
              np.ascontiguousarray(T_wcad[:3, :3].T), np.ascontiguousarray(T_wcad[:3, 3]), np.asarray(sc, float),
              self.Tcw, self.cam, self.sd, self.sd_of_view, self.sxy, self.wm, out)


def available() -> bool:
    return njit is not None
