"""The decomposition's per-frame work in threads (2026-11-30, the latency work of the 11-29 plan).

``decompose.scan_slots`` and ``decompose.collect_slot_samples`` go through frames one after another: per
frame a resolution map and view bins (the scan), or a resampling onto the chart, the coarse shading swap,
an ECC alignment and a warp (the samples). The frames are independent: in the scan each frame only offers
values that are merged in frame order ("the first strictly finer wins", kept here by merging in that
order), and in the samples each slot has one owner frame, so the frames write disjoint slots. Here the
per-frame work runs in a thread pool (OpenCV's remap, resize, blur, ECC and warps and numpy's large
array operations release the GIL) while the calling thread decodes the video and merges the results in
frame order: the same arrays bit for bit. Used by ``decompose.decompose_chart`` with ``fast("decompthreads")``.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..geometry.transforms import inv_T
from ..io.stray import iter_frames
from ..utils.speed import fast
from . import decompose as D

WORKERS = 8


def scan_slots_threaded(geom_c, passes, stride: int = 2, exposure: float = 0.5, min_cos: float = 0.2):
    """``decompose.scan_slots`` with each frame's resolution and bins computed in threads."""
    N = len(geom_c.point)
    best = np.full((D.N_BINS, N), np.inf, np.float32)
    own_p = np.full((D.N_BINS, N), -1, np.int8)
    own_f = np.full((D.N_BINS, N), -1, np.int32)
    t1, t2 = D.local_frames(geom_c.normal)
    info = {}
    flat_best, flat_p, flat_f = best.reshape(-1), own_p.reshape(-1), own_f.reshape(-1)
    for pi, pf in enumerate(passes):
        if geom_c.chart not in pf.charts:
            continue
        Rw, tw = pf.T_world_cad[:3, :3], pf.T_world_cad[:3, 3]
        Pw = (geom_c.point @ Rw.T + tw).astype(np.float64)
        Nw = geom_c.normal @ Rw.T
        T_cad_world = inv_T(pf.T_world_cad)
        ids = [i for i in sorted(pf.T_world_cam)[::stride] if i not in pf.exclude]
        steps = [np.linalg.norm(pf.T_world_cam[i + 1][:3, 3] - pf.T_world_cam[i][:3, 3]) for i in ids if i + 1 in pf.T_world_cam]
        exp_p = exposure if (steps and float(np.median(steps)) < 15.0) else 0.0

        def one(i, Pw=Pw, Nw=Nw, pf=pf, T_cad_world=T_cad_world, exp_p=exp_p):
            fr = D.frame_resolution(geom_c, Pw, Nw, pf.cap.camera(i), pf.T_world_cam[i], pf.T_world_cam.get(i + 1), exp_p,
                                    min_cos=min_cos)
            idx = np.flatnonzero(np.isfinite(fr.eff_mm))
            if len(idx) == 0:
                return None
            c_cad = T_cad_world[:3, :3] @ pf.T_world_cam[i][:3, 3] + T_cad_world[:3, 3]
            return D._view_bins(geom_c, t1, t2, c_cad, idx) * N + idx, fr.eff_mm[idx]

        seen_frames = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for i, r in zip(ids, pool.map(one, ids)):
                if r is None:
                    continue
                seen_frames += 1
                flat, e = r
                better = e < flat_best[flat]
                fb = flat[better]
                flat_best[fb] = e[better]
                flat_p[fb] = pi
                flat_f[fb] = i
        info[pf.name] = {"frames_scanned": len(ids), "frames_seeing": seen_frames, "exposure": exp_p,
                         "step_mm_p50": round(float(np.median(steps)), 2) if steps else None}
    return best, own_p, own_f, info


def collect_slot_samples_threaded(geom, geom_c, cmap, passes, own_p, own_f, reference, ref_valid, align: bool = True,
                                  align_down: int = 4, max_shift_mm: float = 4.0, min_cos: float = 0.2, cache: dict | None = None,
                                  window: int = 12):
    """``decompose.collect_slot_samples`` with each owner frame's work in threads; the same arrays and stats."""
    rows, cols = geom.shape
    N = len(geom.point)
    Nc = len(geom_c.point)
    samples = np.zeros((D.N_BINS, N, 3), np.uint8)
    filled = np.zeros((D.N_BINS, N), bool)
    t1c, t2c = D.local_frames(geom_c.normal)
    has_c = cmap >= 0
    cm_safe = np.where(has_c, cmap, 0)
    cdown = max(1, int(round(1.0 / geom.res)))
    csz = (max(cols // cdown, 1), max(rows // cdown, 1))
    seen_ref = ref_valid.astype(np.float32)
    cs = cv2.resize(seen_ref, csz, interpolation=cv2.INTER_AREA)
    base_c = cv2.resize(reference * seen_ref[..., None], csz, interpolation=cv2.INTER_AREA) / np.maximum(cs, 1e-6)[..., None]
    fillv = np.median(reference[ref_valid], 0) if ref_valid.any() else np.full(3, 128.0, np.float32)
    base_c = np.where(cs[..., None] > 0.2, base_c, fillv)
    base_c = cv2.GaussianBlur(base_c.astype(np.float32), (0, 0), 2.0)
    ref_grey = reference.mean(-1)
    stats = {"decoded": 0, "aligned": 0, "shift_mm": []}
    for pi, pf in enumerate(passes):
        if geom.chart not in pf.charts:
            continue
        mine = own_p == pi
        frames_needed = sorted(set(int(f) for f in np.unique(own_f[mine]) if f >= 0))
        if not frames_needed:
            continue
        Rw, tw = pf.T_world_cad[:3, :3], pf.T_world_cad[:3, 3]
        Pw = (geom.point @ Rw.T + tw).astype(np.float64)
        Nw = geom.normal @ Rw.T
        T_cad_world = inv_T(pf.T_world_cad)
        own_p_flat, own_f_flat = own_p.reshape(-1), own_f.reshape(-1)
        lut_cache = {}
        if cache is not None and all((pi, i) in cache for i in frames_needed):
            source = ((i, None) for i in frames_needed)
        else:
            source = iter_frames(pf.video, frames_needed)

        def job(i, img, pi=pi, pf=pf, Pw=Pw, Nw=Nw, T_cad_world=T_cad_world, own_p_flat=own_p_flat, own_f_flat=own_f_flat,
                lut_cache=lut_cache):
            if cache is not None and (pi, i) in cache:
                rect8, ok = cache[(pi, i)]
            else:
                rect8, ok = D._frame_on_chart(pf, i, img, geom, Pw, Nw, min_cos, lut_cache)
                if cache is not None:
                    cache[(pi, i)] = (rect8, ok)
            rect = rect8.astype(np.float32)
            seen = np.zeros(rows * cols, bool)
            seen[geom.flat_index] = ok
            seen = seen.reshape(rows, cols)
            rect = rect * D._coarse_gain(rect, seen, base_c, csz, (rows, cols))
            shift = None
            if align and geom.chart in ("screen", "back"):
                M = D._align(rect.mean(-1), seen, ref_grey, ref_valid, align_down)
                if M is not None and np.hypot(M[0, 2], M[1, 2]) * geom.res <= max_shift_mm:
                    rect = cv2.warpAffine(rect, M, (cols, rows), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP)
                    seen = cv2.warpAffine(seen.astype(np.uint8), M, (cols, rows), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP) > 0
                    shift = float(np.hypot(M[0, 2], M[1, 2]) * geom.res)
            okv = seen.reshape(-1)[geom.flat_index] & ok & has_c
            idx = np.flatnonzero(okv)
            if len(idx) == 0:
                return shift, None, None
            c_cad = T_cad_world[:3, :3] @ pf.T_world_cam[i][:3, 3] + T_cad_world[:3, 3]
            bc = np.full(Nc, -1, np.int64)
            if fast("decompcache"):
                mark = np.zeros(Nc, bool)
                mark[cm_safe[idx]] = True
                cidx = np.flatnonzero(mark)
            else:
                cidx = np.unique(cm_safe[idx])
            bc[cidx] = D._view_bins(geom_c, t1c, t2c, c_cad, cidx)
            ci = cm_safe[idx]
            b = bc[ci]
            slot_c = b * Nc + ci
            own = (own_p_flat[slot_c] == pi) & (own_f_flat[slot_c] == i)
            sel = idx[own]
            flat = b[own] * N + sel
            vals = rect.reshape(-1, 3)[geom.flat_index[sel]]
            return shift, flat, np.clip(vals, 0, 255).astype(np.uint8)

        def take(res):
            shift, flat, vals = res
            stats["decoded"] += 1
            if shift is not None:
                stats["aligned"] += 1
                stats["shift_mm"].append(shift)
            if flat is not None:
                samples.reshape(-1, 3)[flat] = vals
                filled.reshape(-1)[flat] = True

        pending = deque()
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for i, img in source:
                pending.append(pool.submit(job, i, img))
                while len(pending) > window:
                    take(pending.popleft().result())
            while pending:
                take(pending.popleft().result())
    sh = stats.pop("shift_mm")
    stats["shift_mm_p50"] = round(float(np.median(sh)), 3) if sh else None
    stats["shift_mm_p90"] = round(float(np.percentile(sh, 90)), 3) if sh else None
    return samples, filled, stats
