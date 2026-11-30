"""numpy's small float64 matrix products on the GPU, bit for bit (2026-11-30).

numpy hands ``A @ B`` to OpenBLAS (here 0.3.x, DYNAMIC_ARCH, SkylakeX kernels on a Zen 4), whose kernels add
the products in k order with fused multiply-adds: for (N,3)@(3,3) ``fma(a2, b2, fma(a1, b1, a0 * b0))``,
and for (4,4)@(4,N) the same chain over four terms (checked against exact rational arithmetic on random
rows of 5 to 200,000, 2026-11-30). A single column goes through BLAS's matrix-vector code and sums in
another order, so fewer than eight rows or columns are left to numpy. torch does not fuse (its ``addcmul`` rounds the product first), so
Triton kernels do it with ``tl.fma``. The elementwise steps that follow (a division, an addition) are
correctly rounded on both sides and need nothing special.

``ready()`` checks the kernels against numpy once per process on random data and turns this module off on
any difference (another BLAS, another machine); the callers then keep numpy.
"""
from __future__ import annotations

import numpy as np

_STATE: dict = {}


try:  # module level: Triton reads a kernel's names from its module
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - no Triton
    triton = None

if triton is not None:
    @triton.jit
    def _rows_affine3(p_ptr, m_ptr, t_ptr, out_ptr, n, BLOCK: tl.constexpr):
        # out = P @ M + t for P (n, 3), M (3, 3), t (3,), all float64 and contiguous
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < n
        a0 = tl.load(p_ptr + offs * 3 + 0, mask=ok)
        a1 = tl.load(p_ptr + offs * 3 + 1, mask=ok)
        a2 = tl.load(p_ptr + offs * 3 + 2, mask=ok)
        for j in tl.static_range(3):
            acc = a0 * tl.load(m_ptr + j)
            acc = tl.fma(a1, tl.load(m_ptr + 3 + j), acc)
            acc = tl.fma(a2, tl.load(m_ptr + 6 + j), acc)
            tl.store(out_ptr + offs * 3 + j, acc + tl.load(t_ptr + j), mask=ok)

    @triton.jit
    def _rows_mat3(p_ptr, m_ptr, out_ptr, n, BLOCK: tl.constexpr):
        # out = P @ M for P (n, 3), M (3, 3): no translation (adding 0 would turn -0.0 into 0.0)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < n
        a0 = tl.load(p_ptr + offs * 3 + 0, mask=ok)
        a1 = tl.load(p_ptr + offs * 3 + 1, mask=ok)
        a2 = tl.load(p_ptr + offs * 3 + 2, mask=ok)
        for j in tl.static_range(3):
            acc = a0 * tl.load(m_ptr + j)
            acc = tl.fma(a1, tl.load(m_ptr + 3 + j), acc)
            acc = tl.fma(a2, tl.load(m_ptr + 6 + j), acc)
            tl.store(out_ptr + offs * 3 + j, acc, mask=ok)

    @triton.jit
    def _left4(t_ptr, p_ptr, out_ptr, n, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        # out = (T @ P)[:ROWS] for T (4, 4) and P (4, n), float64 and contiguous
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < n
        p0 = tl.load(p_ptr + offs, mask=ok)
        p1 = tl.load(p_ptr + n + offs, mask=ok)
        p2 = tl.load(p_ptr + 2 * n + offs, mask=ok)
        p3 = tl.load(p_ptr + 3 * n + offs, mask=ok)
        for j in tl.static_range(ROWS):
            acc = tl.load(t_ptr + 4 * j) * p0
            acc = tl.fma(tl.load(t_ptr + 4 * j + 1), p1, acc)
            acc = tl.fma(tl.load(t_ptr + 4 * j + 2), p2, acc)
            acc = tl.fma(tl.load(t_ptr + 4 * j + 3), p3, acc)
            tl.store(out_ptr + j * n + offs, acc, mask=ok)


def _f64(x, dev):
    import torch

    return torch.as_tensor(np.ascontiguousarray(np.asarray(x, np.float64)), device=dev)


def rows_affine3(P, M: np.ndarray, t: np.ndarray):
    """numpy's ``P @ M + t`` for a (n, 3) float64 tensor ``P`` on the GPU and a 3x3 ``M``."""
    import torch

    P = P.contiguous()
    n = P.shape[0]
    if n < 8:
        # a row or a few go through BLAS's matrix-vector code, which sums in another order: numpy itself
        return torch.from_numpy(P.cpu().numpy() @ np.asarray(M, np.float64) + np.asarray(t, np.float64)).to(P.device)
    out = torch.empty_like(P)
    if n:
        _rows_affine3[(triton.cdiv(n, 1024),)](P, _f64(M, P.device), _f64(t, P.device), out, n, BLOCK=1024)
    return out


def rows_mat3(P, M: np.ndarray):
    """numpy's ``P @ M`` for a (n, 3) float64 tensor ``P`` on the GPU and a 3x3 ``M``."""
    import torch

    P = P.contiguous()
    n = P.shape[0]
    if n < 8:
        return torch.from_numpy(P.cpu().numpy() @ np.asarray(M, np.float64)).to(P.device)
    out = torch.empty_like(P)
    _rows_mat3[(triton.cdiv(n, 1024),)](P, _f64(M, P.device), out, n, BLOCK=1024)
    return out


def left4(T: np.ndarray, P, rows: int = 3):
    """numpy's ``(T @ P)[:rows]`` for a 4x4 ``T`` and a (4, n) float64 tensor ``P`` on the GPU."""
    import torch

    P = P.contiguous()
    n = P.shape[1]
    if n < 8:
        # one column goes through BLAS's matrix-vector code, which sums in another order: numpy itself
        return torch.from_numpy(np.ascontiguousarray((np.asarray(T, np.float64) @ P.cpu().numpy())[:rows])).to(P.device)
    out = torch.empty((rows, n), dtype=torch.float64, device=P.device)
    if n:
        _left4[(triton.cdiv(n, 1024),)](_f64(T, P.device), P, out, n, ROWS=rows, BLOCK=1024)
    return out


def ready() -> bool:
    """Whether the kernels reproduce numpy here (checked once per process; False without CUDA/Triton)."""
    if "ok" in _STATE:
        return _STATE["ok"]
    ok = False
    try:
        import torch

        if triton is not None and torch.cuda.is_available():
            rng = np.random.default_rng(20261130)
            P = rng.normal(0, 300, (50_000, 3)) * rng.uniform(1e-3, 1, (50_000, 1))
            R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            t = rng.normal(0, 100, 3)
            a = rows_affine3(_f64(P, "cuda"), R.T, t).cpu().numpy()
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t
            Ph = np.stack([P[:, 0], P[:, 1], P[:, 2], np.ones(len(P))])
            b = left4(T, _f64(Ph, "cuda")).cpu().numpy()
            c = rows_mat3(_f64(P, "cuda"), R.T).cpu().numpy()
            ok = a.tobytes() == (P @ R.T + t).tobytes() and b.tobytes() == np.ascontiguousarray((T @ Ph)[:3]).tobytes() \
                and c.tobytes() == (P @ R.T).tobytes()
    except Exception:  # pragma: no cover - no GPU / Triton
        ok = False
    _STATE["ok"] = ok
    return ok
