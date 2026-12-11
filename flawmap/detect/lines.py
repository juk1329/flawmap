"""Hairline cracks and long faint scratches as curves on a face's surface colour, judged a contrario
(2026-11-30, the 11-29 plan's item 3-0; ``crackline``, tried before it is trusted).

A cracked back glass shows on the inspection's surface colour (the decomposition's albedo) as a network of
thin dark lines a few grey levels below the glass (ex3, a Galaxy back: about 3 grey levels, 1.2 L). That is
under the per-texel thresholds of the surface-line channel (a Sato response of 2 L), but the lines are long:
integrated along their length they stand far out of what the face's own background produces. In single video
frames the same cracks mostly show as glints at some angles (and lie 1-2 mm off the pose's projection before
the decomposition's per-frame alignment), so the aligned surface colour is where they are followed. Here:

1. the lightness is high-passed (a normalised 0.8 mm blur over the texels that count) and filtered by elongated
   second-derivative-of-Gaussian kernels in 16 directions (0.12 mm across, 0.8 mm along): the response to a dark
   line and its direction;
2. ridge centrelines: texels whose response is the largest across their line (non-maximum suppression);
3. curves: centreline texels above ``z_lo`` robust deviations of the face's own response, joined to their
   8-neighbours whose direction is within two steps (22.5 deg): smooth curves, bends allowed;
4. each curve is judged a contrario (Desolneux, Moisan and Morel; the Deep-NFA and crack-detection uses of it):
   along the curve, points one correlation length apart (``lam_mm``) each have the probability p of the face's
   centrelines to reach their response; the number of false alarms is ``N_tests * prod(min(1, b p))`` with ``b``
   the curves' branching (how many continuations a chain could have taken, so long chains of mediocre texels are
   not significant). Curves with ``log10 NFA <= log10_eps`` and at least ``min_len_mm`` long are kept.

The caller keeps out what is not a defect, as for the other channels: the outline band, set-in parts, raised
areas and design elements (``detect.multiview``). Nothing here learns from defect examples.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

N_DIR = 16
_KERNELS: dict = {}


@dataclass
class Curve:
    rows: np.ndarray            # texels of the curve
    cols: np.ndarray
    length_mm: float            # end-to-end extent
    n_samples: int              # independent points along it
    log10_nfa: float
    mean_z: float
    depth: float = 0.0          # median of (mean of the two sides 0.4-1.0 mm out) - centre, lightness units of L
    step: float = 0.0           # median |side - other side|: an edge (a seam of the mosaic) has step ~ depth or more


def _kernel(theta: float, s_across: float, s_along: float) -> np.ndarray:
    half = int(math.ceil(3 * max(s_across, s_along)))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    c, s = math.cos(theta), math.sin(theta)
    a = -xx * s + yy * c          # across the line
    l = xx * c + yy * s           # along it
    g = np.exp(-0.5 * (a / s_across) ** 2 - 0.5 * (l / s_along) ** 2)
    k = (a ** 2 / s_across ** 4 - 1 / s_across ** 2) * g     # > 0 response for a dark valley along theta
    k -= k.mean()
    return (k / np.abs(k).sum()).astype(np.float32)


def line_response(L: np.ndarray, valid: np.ndarray, res: float, across_mm: float = 0.12, along_mm: float = 0.8,
                  bg_mm: float = 0.8) -> np.ndarray:
    """Per direction the response to a dark line, (N_DIR, rows, cols) float32. The high-pass is a normalised blur
    over ``valid`` only, so the face's border does not ring."""
    v = valid.astype(np.float32)
    f = np.where(valid, L, 0.0).astype(np.float32)
    sb = bg_mm / res
    bv = cv2.GaussianBlur(v, (0, 0), sb)
    with np.errstate(all="ignore"):
        hp = np.where(bv > 0.2, f - cv2.GaussianBlur(f, (0, 0), sb) / np.maximum(bv, 1e-6), 0.0).astype(np.float32)
    hp[~valid] = 0.0
    key = (round(across_mm / res, 4), round(along_mm / res, 4))
    if key not in _KERNELS:
        _KERNELS[key] = [_kernel(t, key[0], key[1]) for t in np.linspace(0, np.pi, N_DIR, endpoint=False)]
    return np.stack([cv2.filter2D(hp, -1, k) for k in _KERNELS[key]])


def _centrelines(R: np.ndarray):
    Rm = R.max(0)
    D = R.argmax(0)
    out = np.zeros(Rm.shape, bool)
    for k in range(N_DIR):
        t = k * np.pi / N_DIR
        nx, ny = -math.sin(t), math.cos(t)          # across the line
        a = ndi.shift(Rm, (-ny, -nx), order=1, mode="nearest")
        b = ndi.shift(Rm, (ny, nx), order=1, mode="nearest")
        out |= (D == k) & (Rm >= a) & (Rm >= b)
    return Rm, D, out


def _link(on: np.ndarray, D: np.ndarray, max_dd: int = 2):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    idx = -np.ones(on.shape, np.int64)
    rr, cc = np.nonzero(on)
    idx[rr, cc] = np.arange(len(rr))
    H, W = on.shape
    rows, cols = [], []
    for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        a = np.nonzero(ok)[0]
        b = idx[r2[ok], c2[ok]]
        m = b >= 0
        a, b = a[m], b[m]
        dd = np.abs(D[rr[a], cc[a]] - D[rr[b], cc[b]])
        dd = np.minimum(dd, N_DIR - dd)
        m = dd <= max_dd
        rows.append(a[m])
        cols.append(b[m])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(rr), len(rr)))
    _, lab = connected_components(g, directed=False)
    return rr, cc, lab


def crack_curves(L: np.ndarray, support: np.ndarray, res: float, response_valid: np.ndarray | None = None,
                 b: float = 4.0, z_lo: float = 1.5, lam_mm: float = 0.8, min_len_mm: float = 2.0, log10_eps: float = 0.0,
                 border_mm: float = 1.0) -> list[Curve]:
    """Significant dark curves of a face (see the module text). ``support``: the texels a curve may lie on (and
    the background statistics come from); ``response_valid``: the texels the high-pass sees (default
    ``support``)."""
    R = line_response(L, support if response_valid is None else response_valid, res)
    Rm, D, cl = _centrelines(R)
    # lines along the response's own border are that border, not the face
    sup = ndi.binary_erosion(support, iterations=max(1, int(round(border_mm / res))))
    vals = Rm[sup]
    if vals.size < 1000:
        return []
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med))) + 1e-9
    z = np.where(sup, (Rm - med) / mad, -np.inf).astype(np.float32)
    cl &= sup
    tail = np.sort(z[cl])                         # the centrelines' own distribution (they are maxima across)
    if tail.size < 100:
        return []
    rr, cc, lab = _link(cl & (z >= z_lo), D)
    lam = lam_mm / res
    log_tests = math.log10(float(sup.sum()) * N_DIR)
    order = np.argsort(lab, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(lab[order])) + 1, len(order)]
    out = []
    for s0, s1 in zip(starts[:-1], starts[1:]):
        ids = order[s0:s1]
        if len(ids) < 3:
            continue
        r, c = rr[ids], cc[ids]
        ext = math.hypot(int(r.max()) - int(r.min()), int(c.max()) - int(c.min())) * res
        if ext < min_len_mm:
            continue
        zz = z[r, c]
        # independent points: the strongest texel, then others at least lam from all taken (greedy)
        o = np.argsort(-zz)
        pts = np.stack([r[o], c[o]], 1).astype(np.float32)
        taken = np.zeros(len(o), bool)
        keep = []
        for j in range(len(o)):
            if taken[j]:
                continue
            keep.append(j)
            taken |= ((pts - pts[j]) ** 2).sum(1) < lam * lam
        zs = zz[o][keep]
        p = np.maximum(1.0 - np.searchsorted(tail, zs) / len(tail), 1.0 / len(tail))
        lg = log_tests + float(np.sum(np.log10(np.minimum(1.0, b * p))))
        if lg <= log10_eps:
            dep, stp = line_profile(L, sup, res, r, c)
            out.append(Curve(r, c, ext, len(keep), lg, float(zz.mean()), dep, stp))
    out.sort(key=lambda cv: cv.log10_nfa)
    return out


def line_profile(L: np.ndarray, support: np.ndarray, res: float, r: np.ndarray, c: np.ndarray, step_px: int = 3) -> tuple[float, float]:
    """Is a curve a line or an edge? The lightness across it every ``step_px`` texels along (local direction from the
    curve's texels within 1 mm): depth = mean of the two sides (0.4-1.0 mm out) minus the centre (+-0.15 mm), and
    step = |one side - the other|. A crack or a scratch is a line (step well under the depth); the seams of the
    surface-colour mosaic are edges (on the cc53 iPad back 2026-11-30: step/depth 1.1-4.6 for the seams, 0.4-0.6 for
    the scratch)."""
    H, W = L.shape
    offs = np.arange(-10, 11) * (0.1 / res)
    pts = np.stack([c, r], 1).astype(float)
    deps, stps = [], []
    for j in range(0, len(r), step_px):
        near = np.hypot(pts[:, 0] - pts[j, 0], pts[:, 1] - pts[j, 1]) < 1.0 / res
        q = pts[near] - pts[near].mean(0)
        if len(q) < 3:
            continue
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        ac, ar = -vt[0][1], vt[0][0]
        rr = np.clip(np.round(r[j] + offs * ar).astype(int), 0, H - 1)
        cc = np.clip(np.round(c[j] + offs * ac).astype(int), 0, W - 1)
        if not support[rr, cc].all():
            continue
        pr = L[rr, cc]
        sm, sp = pr[0:7].mean(), pr[14:21].mean()
        deps.append(0.5 * (sm + sp) - pr[8:13].min())
        stps.append(abs(sp - sm))
    if len(deps) < 5:
        return 0.0, float("inf")
    return float(np.median(deps)), float(np.median(stps))
