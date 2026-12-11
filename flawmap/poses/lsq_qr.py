"""``lsqqr`` (2026-11-30, a trial: it changes results in the last bits): a cheaper SVD step for scipy's
trust-region least squares.

scipy's ``least_squares`` ('trf' with the exact trust-region solver) takes ``U, s, V = svd(J_h)`` of the scaled
Jacobian at every step and uses U only as ``U.T.dot(f)``. For a tall Jacobian LAPACK's gesdd itself first factors
J_h = QR (dgeqrf), takes the SVD of the small R, forms Q explicitly (dorgqr) and multiplies U = Q U_R (dgemm); the
last two are about two thirds of its work. Here the same QR and the same gesdd on R give the same singular values
and right vectors bit for bit (checked), and U^T f is formed as U_R^T (Q^T f) with Q^T f by applying the
reflectors (dormqr). That product differs from gesdd's in the last bits (~1e-15), so the fits may differ at the
rounding level: judged by the gate like every switch that changes results.

Only least-squares calls made inside ``qr_svd()`` on the calling thread take this route; other threads and other
calls see scipy's own SVD.
"""
from __future__ import annotations

import threading

import numpy as np
import scipy.linalg as sl
from scipy.linalg import lapack

_LOCAL = threading.local()
_ORIG = None


class _QtU:
    """Stands in for U where trf only ever does ``U.T.dot(f)``."""

    def __init__(self, qr: np.ndarray, tau: np.ndarray, ur: np.ndarray):
        self.qr, self.tau, self.ur = qr, tau, ur

    @property
    def T(self):
        return self

    def dot(self, f):
        f = np.asarray(f, dtype=float)
        n = self.ur.shape[0]
        c, _, info = lapack.dormqr("L", "T", self.qr, self.tau, f[:, None].copy(), lwork=max(1, 64 * n))
        if info != 0:
            raise RuntimeError(f"dormqr failed ({info})")
        return self.ur.T.dot(c[:n, 0])


def _svd(a, full_matrices=True, **kw):
    if (getattr(_LOCAL, "on", False) and not full_matrices and not kw and getattr(a, "ndim", 0) == 2
            and a.shape[1] >= 2 and a.shape[0] >= 2 * a.shape[1]):
        # gesdd takes its QR path from m >= 11 n / 6 on; at 2 n and over the R and its SVD are gesdd's own
        (qr, tau), r = sl.qr(a, mode="raw")
        ur, s, vt = sl.svd(r, full_matrices=False)
        return _QtU(qr, tau, ur), s, vt
    return _ORIG(a, full_matrices=full_matrices, **kw)


class qr_svd:
    """``with qr_svd(): least_squares(...)``: the calls on this thread use the QR route."""

    def __enter__(self):
        global _ORIG
        import scipy.optimize._lsq.trf as trf

        if _ORIG is None:
            _ORIG = trf.svd if trf.svd is not _svd else sl.svd
        if trf.svd is not _svd:
            trf.svd = _svd
        self._prev = getattr(_LOCAL, "on", False)
        _LOCAL.on = True
        return self

    def __exit__(self, *exc):
        _LOCAL.on = self._prev
        return False
