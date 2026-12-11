"""Hairline cracks and fine scratches looked for again on the realistic view (2026-12-01, ``realcrack``).

The inspection judges a face on its surface colour, the frames with the reflections taken out. A hairline crack
or a fine scratch in glass hardly changes that colour: it shows as a glint, a thin bright line that lights up
only in the few views where the light and the camera meet its walls. The realistic view (C7,
``recon.candidates.c7_hybrid``) keeps exactly that: per picked frame the residual of the frame against the
fitted reflection model C1, rectified onto the face chart (0.25 mm) and aligned per view, so a crack that glints
in a frame is in that frame's residual, at its own place on the face. What the surface colour already holds
(print, engraved text, the mosaic of the decomposition) is in C1 and cancels in the residual.

Per face (one recording):
1. per residual view the response to a bright thin line: lightness high-passed over 1 mm, oriented second
   derivatives of a Gaussian in 16 directions (0.12 mm across, 0.8 mm along; ``detect.lines``), the largest;
2. per texel the third largest response over the views (a glint fixed to the surface shows in a few views; a
   room reflection sweeps across the face) in robust units of the face, and the share of the views that see
   the texel in which it passes four robust deviations;
3. curves on that map, judged a contrario (``detect.lines.crack_curves``) inside the face: not within 3 mm of
   its outline, not on the inspection's design elements (3 mm around them);
4. a curve is kept when
   - its median view share is at most 0.06 (logos, engraved text and parts light up in many more views: on the
     cc53 iPad 0.10-0.45, cracks on the ex3 Galaxy 0.02-0.05) and its mean strength is at least 6;
   - it is not a straight line along the outline (within 15 mm and 15 degrees: a curved glass edge, a
     chamfer) or along a design element (within 10 mm: a camera module's wall);
   - cut into 1.5 mm pieces, at least 40% of them glint in some view (the median response along the piece,
     taken within one texel for the views' alignment, at least 6), and in the best view of at least 60% of
     those the residual across the piece is a line on a quiet background (centre over both sides 1-2 mm out by
     more than the step between the sides and 4 robust deviations of the sides: the edge of a reflection blob
     has a step, its inside a busy background);
   - the surface colour has no step across it (at most 5 grey levels) and no strong edge within 2 mm (a part's
     border).

Checked on nine real faces and three synthetic ones (2026-12-01): the cracked Galaxy back (two recordings)
7 and 3 curves along its cracks, its screen 4 fine scratches (and 0 in the other recording), the iPads 0 on
four faces and 2 beside a camera module the inspection had not marked, the synthetic faces 0. A glint does
not tell a crack from a fine scratch or the edge of a removed film (the ex3 back has one, a 12 x 50 mm
rectangle, found as two lines): the defects are named "실금·흠집" and come with the views they glint in.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from .lines import N_DIR, _kernel, crack_curves

CFG = {"k": 3, "level_mad": 4.0, "share_max": 0.06, "min_z": 6.0, "min_len_mm": 8.0, "log10_nfa": -3.0,
       "edge_mm": 3.0, "design_mm": 3.0, "par_edge_mm": 15.0, "par_design_mm": 10.0, "par_deg": 15.0,
       "piece_mm": 1.5, "piece_z": 6.0, "frac_glint": 0.4, "frac_line": 0.6, "step_max": 5.0, "surface_edge_mm": 2.0}


@dataclass
class Candidate:
    rows: np.ndarray            # texels on the residual views' grid
    cols: np.ndarray
    res: float
    length_mm: float
    log10_nfa: float
    mean_z: float
    share: float
    frac_glint: float
    frac_line: float
    surface_step: float
    best_views: list = field(default_factory=list)      # view numbers, strongest first

    @property
    def uv(self) -> np.ndarray:
        """Chart mm of the texels (the grid's texel centres)."""
        return np.stack([(self.cols + 0.5) * self.res, (self.rows + 0.5) * self.res], 1)


def _kernels(res: float) -> np.ndarray:
    return np.stack([_kernel(t, max(0.12 / res, 0.6), 0.8 / res) for t in np.linspace(0, np.pi, N_DIR, endpoint=False)])


def _load_view(path: Path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] not in (3, 4):
        return None, None
    # WebP drops an alpha that is all opaque: such a view sees the whole grid
    a = im[..., 3].astype(np.float32) / 255.0 if im.shape[2] == 4 else np.ones(im.shape[:2], np.float32)
    y = ((im[..., :3].astype(np.float32) / 255.0 - 0.5) / 0.5).mean(2)
    return y, a > 0.6


def _high_pass(y: np.ndarray, valid: np.ndarray, res: float) -> np.ndarray:
    s = 1.0 / res
    bg = cv2.GaussianBlur(np.where(valid, y, 0), (0, 0), s) / np.maximum(cv2.GaussianBlur(valid.astype(np.float32), (0, 0), s), 1e-3)
    return np.where(valid, y - bg, 0).astype(np.float32)


def view_responses(files: list[Path], res: float, log=None) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Per view the largest bright-line response over the directions (float16, V x H x W), which texels each view
    sees, and the views' residual lightness (for the judging). On the GPU when there is room, else OpenCV."""
    ks = _kernels(res)
    Ys, Vs = [], []
    for f in files:
        y, v = _load_view(f)
        if y is None:
            continue
        Ys.append(y)
        Vs.append(v)
    if not Ys:
        return np.zeros((0, 1, 1), np.float16), np.zeros((0, 1, 1), bool), []
    H, W = Ys[0].shape
    hps = [_high_pass(y, v, res) for y, v in zip(Ys, Vs)]
    S = np.zeros((len(hps), H, W), np.float16)
    done = False
    try:
        from ..utils.gpu import cuda_ready, release_cache

        if cuda_ready("realcrack", need_bytes=int(1.5e9)):
            import torch

            k = torch.from_numpy(ks[:, None]).cuda()
            pad = ks.shape[-1] // 2
            try:
                for a in range(0, len(hps), 8):
                    x = torch.from_numpy(np.stack(hps[a:a + 8])[:, None]).cuda()
                    # filter2D correlates; conv2d correlates too: the same kernel orientation
                    r = torch.nn.functional.conv2d(-x, k, padding=pad).amax(1)
                    S[a:a + len(r)] = r.cpu().numpy().astype(np.float16)
                done = True
            finally:
                release_cache()
    except Exception as e:  # pragma: no cover - no GPU or out of memory: OpenCV below
        if log:
            log(f"  realistic crack check: GPU filtering failed ({type(e).__name__}); OpenCV")
    if not done:
        for i, hp in enumerate(hps):
            S[i] = np.max([cv2.filter2D(-hp, -1, kk) for kk in ks], axis=0).astype(np.float16)
    V = np.stack(Vs)
    S[~V] = 0
    return S, V, Ys


def find(real_face: Path, design_atlas: np.ndarray | None, texture_atlas: np.ndarray | None, cfg: dict | None = None,
         log=None) -> tuple[list[Candidate], dict]:
    """The crack candidates of one face from its realistic-view folder (``bundle/real/<face>``). ``design_atlas``:
    the inspection's design elements (bool, atlas pixels), ``texture_atlas``: the inspection texture (atlas RGB);
    both cut to the face by the manifest's atlas rectangle."""
    c = {**CFG, **(cfg or {})}
    man = json.loads((real_face / "manifest.json").read_text())
    u = man["ulr"]
    res = float(u["res_mm"])
    H, W = u["shape"]
    files = [real_face / v["file"] for v in u["views"]]
    S, V, Ys = view_responses(files, res, log)
    info = {"views": int(len(S)), "curves": 0, "kept": 0}
    if len(S) < 10:
        return [], info
    Sf = S.astype(np.float32)
    kth = np.sort(Sf, axis=0)[-c["k"]]
    pos = kth[kth > 0]
    if pos.size < 1000:
        return [], info
    med = float(np.median(pos))
    mad = 1.4826 * float(np.median(np.abs(pos - med))) + 1e-9
    z = ((kth - med) / mad).astype(np.float32)
    level = med + c["level_mad"] * mad
    seen_n = V.sum(0)
    share = (Sf > level).sum(0) / np.maximum(seen_n, 1)
    seen = seen_n >= 10
    fr = man["face"]["rect"]                      # x, y, w, h of the face in the atlas (0.1 mm pixels)

    def on_grid(img, interp):
        return cv2.resize(img[fr[1]:fr[1] + fr[3], fr[0]:fr[0] + fr[2]], (W, H), interpolation=interp)

    design = np.zeros((H, W), bool)
    if design_atlas is not None:
        design = on_grid(design_atlas.astype(np.uint8), cv2.INTER_NEAREST) > 0
    design_d = ndi.binary_dilation(design, iterations=max(1, int(round(c["design_mm"] / res)))) if design.any() else design
    inside = np.pad(np.ones((H - 2, W - 2), bool), 1)
    to_border = ndi.distance_transform_edt(inside) * res
    to_design = ndi.distance_transform_edt(~design) * res if design.any() else np.full((H, W), 1e9)
    support = (to_border >= c["edge_mm"]) & ~design_d & seen
    alb = None
    to_edge = np.full((H, W), 1e9)
    if texture_atlas is not None:
        alb = on_grid(texture_atlas, cv2.INTER_AREA).astype(np.float32)
        alb = alb.mean(2) if alb.ndim == 3 else alb
        e = cv2.Canny(cv2.GaussianBlur(np.clip(alb, 0, 255).astype(np.uint8), (0, 0), 1.0), 20, 40) > 0
        if e.any():
            to_edge = ndi.distance_transform_edt(~e) * res
    curves = crack_curves(-z, support, res, response_valid=inside & seen, log10_eps=c["log10_nfa"], min_len_mm=c["min_len_mm"])
    info["curves"] = len(curves)
    Sd = np.stack([cv2.dilate(Sf[v], np.ones((3, 3), np.uint8)) for v in range(len(Sf))])
    out = []
    for cv in curves:
        sh = float(np.median(share[cv.rows, cv.cols]))
        if sh > c["share_max"] or cv.mean_z < c["min_z"]:
            continue
        pts = np.stack([cv.cols, cv.rows], 1).astype(float)
        d = pts - pts.mean(0)
        ax = np.linalg.svd(d, full_matrices=False)[2][0]
        ang = math.degrees(math.atan2(ax[1], ax[0])) % 90.0
        straight = min(ang, 90.0 - ang) < c["par_deg"]
        if straight and float(np.median(to_border[cv.rows, cv.cols])) < c["par_edge_mm"]:
            continue
        if straight and float(np.median(to_design[cv.rows, cv.cols])) < c["par_design_mm"]:
            continue
        if float(np.median(to_edge[cv.rows, cv.cols])) < c["surface_edge_mm"]:
            continue
        nrm = np.array([-ax[1], ax[0]])
        t = d @ ax
        order = np.argsort(t)
        k = np.floor((t[order] - t[order].min()) * res / c["piece_mm"]).astype(int)
        n = glint = line_ok = 0
        steps, best = [], {}
        for j in np.unique(k):
            idx = order[k == j]
            if len(idx) < 3:
                continue
            n += 1
            rr, cc = cv.rows[idx], cv.cols[idx]
            sees = V[:, rr, cc].mean(1) >= 0.5
            prof = np.where(sees, np.median(Sd[:, rr, cc], axis=1), -np.inf)
            b = int(np.argmax(prof))
            if alb is not None:
                steps.append(_side_step(alb, rr, cc, nrm, res, 0.75, 1.5))
            if (prof[b] - med) / mad < c["piece_z"]:
                continue
            glint += 1
            best[b] = best.get(b, 0.0) + float(prof[b])
            cen, step, smad = _across(Ys[b], rr, cc, nrm, res)
            if cen > step and cen > 4 * smad:
                line_ok += 1
        fg, fl = glint / max(n, 1), line_ok / max(glint, 1)
        st = float(np.median(steps)) if steps else 0.0
        if fg < c["frac_glint"] or fl < c["frac_line"] or st > c["step_max"]:
            continue
        out.append(Candidate(cv.rows, cv.cols, res, cv.length_mm, cv.log10_nfa, cv.mean_z, sh, fg, fl, st,
                             [b for b, _ in sorted(best.items(), key=lambda x: -x[1])]))
    info["kept"] = len(out)
    return out, info


def _side_step(img, rr, cc, nrm, res, a_mm, b_mm) -> float:
    H, W = img.shape
    side = []
    for sgn in (-1, 1):
        vals = []
        for o in np.arange(a_mm, b_mm + 1e-6, res):
            r = np.clip(np.round(rr + sgn * o / res * nrm[1]).astype(int), 0, H - 1)
            c = np.clip(np.round(cc + sgn * o / res * nrm[0]).astype(int), 0, W - 1)
            vals.append(np.median(img[r, c]))
        side.append(np.median(vals))
    return float(abs(side[0] - side[1]))


def _across(y, rr, cc, nrm, res):
    """Centre over the two sides (1-2 mm out), the step between the sides, and the sides' spread."""
    H, W = y.shape
    offs = np.arange(-2.0, 2.0 + 1e-6, res)
    vals = []
    for o in offs:
        r = np.clip(np.round(rr + o / res * nrm[1]).astype(int), 0, H - 1)
        c = np.clip(np.round(cc + o / res * nrm[0]).astype(int), 0, W - 1)
        vals.append(np.median(y[r, c]))
    vals = np.array(vals)
    centre = vals[np.abs(offs) <= 0.3].max()
    left, right = vals[offs <= -1.0], vals[offs >= 1.0]
    sides = np.r_[left, right]
    return (centre - 0.5 * (np.median(left) + np.median(right)), abs(np.median(left) - np.median(right)),
            1.4826 * np.median(np.abs(sides - np.median(sides))) + 1e-4)


def evidence_images(real_face: Path, cand: Candidate, out_dir: Path, stem: str, n: int = 2) -> list[dict]:
    """Crops of the residual views the candidate glints in most (contrast stretched, the curve framed), and the
    whole view with its box: what the realistic view adds to the surface at that angle."""
    man = json.loads((real_face / "manifest.json").read_text())
    views = man["ulr"]["views"]
    out_dir.mkdir(parents=True, exist_ok=True)
    res = cand.res
    r0, r1 = int(cand.rows.min()), int(cand.rows.max())
    c0, c1 = int(cand.cols.min()), int(cand.cols.max())
    pad = int(round(4.0 / res))
    ev = []
    for k, b in enumerate(cand.best_views[:n]):
        y, _ = _load_view(real_face / views[b]["file"])
        if y is None:
            continue
        H, W = y.shape
        vis = np.clip(128 + y * 500, 0, 255).astype(np.uint8)
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        ra, rb, ca, cb = max(0, r0 - pad), min(H, r1 + pad + 1), max(0, c0 - pad), min(W, c1 + pad + 1)
        crop = vis[ra:rb, ca:cb]
        sc = max(1, int(round(360 / max(crop.shape[:2]))))
        crop = cv2.resize(crop, (crop.shape[1] * sc, crop.shape[0] * sc), interpolation=cv2.INTER_NEAREST)
        full = vis.copy()
        cv2.rectangle(full, (ca, ra), (cb - 1, rb - 1), (0, 0, 255), 2)
        sf = max(1, int(round(720 / max(full.shape[:2]))))
        full = cv2.resize(full, (full.shape[1] * sf, full.shape[0] * sf), interpolation=cv2.INTER_NEAREST)
        cp, fp = out_dir / f"{stem}_{k + 1}_crop.jpg", out_dir / f"{stem}_{k + 1}_full.jpg"
        cv2.imwrite(str(cp), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(fp), full, [cv2.IMWRITE_JPEG_QUALITY, 90])
        ev.append({"view": int(b), "crop": cp.name, "full": fp.name, "res_mm": round(res / sc, 3)})
    return ev


def _view_frames(work: Path | None, recording: str | None) -> list[int] | None:
    """The video frame of each stored view (the fitting folder's ``c7/artifact/views.json``), or None."""
    if work is None or not recording:
        return None
    p = next((q for q in (Path(work) / recording / "c7" / "artifact" / "views.json", Path(work) / recording / "c7" / "views.json")
              if q.exists()), None)
    if p is None:
        return None
    try:
        return [int(v["frame"]) for v in json.loads(p.read_text())["views"]]
    except Exception:  # pragma: no cover - an older folder
        return None


def add_to_run(run_dir: str | Path, faces: list[dict], work: Path | None = None, log=print) -> dict:
    """Looks for crack candidates on every face the realistic view was built for and adds them to the result:
    ``bundle/defects.json`` (with evidence images) and ``run.json`` (``defects`` and ``realistic_check``). A
    candidate on an inspection defect's place (within 1 mm of its box) is left out. Returns per face what was
    looked at and added."""
    from ..anchor.template import model_of_run
    from ..io.stray import read_stray
    from ..pipeline import PART_KO, describe_location

    run_dir = Path(run_dir)
    bundle = run_dir / "bundle"
    rep = json.loads((run_dir / "run.json").read_text())
    dpath = bundle / "defects.json"
    data = json.loads(dpath.read_text())
    des = cv2.imread(str(bundle / "design.png"), cv2.IMREAD_UNCHANGED)
    design_atlas = des[..., 3] > 0 if des is not None and des.ndim == 3 and des.shape[2] == 4 else None
    texture = cv2.imread(str(bundle / "texture.jpg"))
    model = model_of_run(rep)
    defects = data.setdefault("defects", [])
    next_id = max((int(d["id"]) for d in defects), default=0) + 1
    passes = {p.get("name"): p for p in rep.get("passes", [])}
    summary = {}
    for f in faces:
        face, pname = f["face"], f.get("pass", f["face"])
        real_face = bundle / "real" / face
        if not (real_face / "manifest.json").exists():
            continue
        cands, info = find(real_face, design_atlas, texture, log=log)
        frames = _view_frames(work, f.get("recording"))
        ts = None
        if frames is not None and pname in passes and passes[pname].get("root"):
            try:
                ts = np.asarray(read_stray(Path(passes[pname]["root"])).timestamps, float)
            except Exception:  # pragma: no cover
                ts = None
        w, l = model.chart_size(face)
        added = []
        for cand in cands:
            uv = cand.uv
            u, v = (float(x) for x in uv.mean(0))
            box = [float(x) for x in (*uv.min(0), *uv.max(0))]
            if any(d.get("chart") == face and d.get("unwrap") and
                   d["unwrap"]["bbox"][0] - 1 <= u <= d["unwrap"]["bbox"][2] + 1 and d["unwrap"]["bbox"][1] - 1 <= v <= d["unwrap"]["bbox"][3] + 1
                   for d in defects):
                continue
            did = next_id
            next_id += 1
            if face == "back":
                cen, nrm = [w / 2 - u, l / 2 - v, float(model.z_back)], [0.0, 0.0, -1.0]
            else:
                cen, nrm = [u - w / 2, l / 2 - v, float(model.z_front)], [0.0, 0.0, 1.0]
            ev = evidence_images(real_face, cand, bundle / "evidence", f"r{did}")
            for e in ev:
                fr = frames[e["view"]] if frames is not None and e["view"] < len(frames) else None
                e.update({"pass": pname, "frame": fr,
                          "time_s": round(float(ts[fr] - ts[0]), 2) if (ts is not None and fr is not None and fr < len(ts)) else 0.0,
                          "crop": f"evidence/{e['crop']}", "full": f"evidence/{e['full']}", "source": "realistic view"})
            sure = cand.frac_glint >= 0.8 and cand.frac_line >= 0.8
            seen = len(json.loads((real_face / "manifest.json").read_text())["ulr"]["views"])
            # a glint alone does not tell a hairline crack from a fine scratch or the edge of a film: both names
            d = {"id": did, "type": "scratch", "label_ko": "실금·흠집", "part": face, "part_ko": PART_KO.get(face, face),
                 "chart": face, "score": round(float(cand.mean_z), 2), "confidence": "medium" if sure else "low",
                 "persistence": round(float(cand.share), 3), "channels": {"glint_share": round(float(cand.share), 3)},
                 "n_views": seen, "centroid_mm": cen, "normal": nrm,
                 "unwrap": {"chart": face, "u": u, "v": v, "bbox": box},
                 "size": {"area_mm2": round(float(cand.length_mm * 0.25), 2), "length_mm": round(float(cand.length_mm), 2)},
                 "location_ko": describe_location(model, face, u, v), "evidence": ev,
                 "detector": {"channel": "realistic glint line", "signals": {
                     "log10_nfa": round(float(cand.log10_nfa), 1), "strength": round(float(cand.mean_z), 1),
                     "view_share": round(float(cand.share), 3), "glinting_pieces": round(float(cand.frac_glint), 2),
                     "line_on_quiet": round(float(cand.frac_line), 2), "surface_step": round(float(cand.surface_step), 1)}}}
            defects.append(d)
            added.append(did)
        summary[face] = {**info, "added": added}
        log(f"  realistic crack check, {face}: {info['curves']} curves, {info['kept']} kept, {len(added)} added")
    dpath.write_text(json.dumps(data))
    rep.setdefault("defects", [])
    for d in defects:
        if d.get("detector", {}).get("channel") == "realistic glint line" and not any(x.get("id") == d["id"] for x in rep["defects"]):
            rep["defects"].append({k: d[k] for k in ("id", "type", "part", "score", "confidence", "persistence", "unwrap", "size", "location_ko")})
    rep["realistic_check"] = summary
    (run_dir / "run.json").write_text(json.dumps(rep, indent=1))
    return summary
