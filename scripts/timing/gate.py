"""The quality gate of the 2026-11-29 plan: is a result-changing speed-up "not worse" than the baseline?

    python scripts/timing/gate.py inspect <base run> <new run> [--psnr-floor 40]
    python scripts/timing/gate.py synth <base run> <new run> [...more pairs]
    python scripts/timing/gate.py real --base <compare dir> [...] --new <compare dir> [...]

inspect (a real recording, no ground truth; the plan's table (a)):
- size: length/width within 0.05 mm, thickness within 0.02 mm, same corner radius and matched device;
- the same 180-degree twin (|yaw| of T_world_cad within 1 degree), keyframe camera centres (device frame)
  p50 <= 0.05 mm and max <= 0.3 mm; registration median px <= base + 0.02; mask IoU p50 >= base - 0.002;
- texture: PSNR of bundle/texture.jpg >= the floor, gradient energy no more than 1 % lower; coverage within
  0.1 percentage points;
- defects one to one (same chart and type, centroid within 1 mm, score within 10 %, same confidence), the
  same number of design elements, no new defect.
synth: found >= and false alarms <= the base's (eval.json of flawmap.synth.evaluate); camera errors not
  above 1.1 x the base's + (0.01 deg, 0.02 mm).
real (held-out frames of `flawmap compare`, candidates c1 and c7; the plan's table (c)): per recording,
  psnr_g, ssim_g, hf_ncc >= base mean - max(base range, eps) and lpips_g <= base mean + max(range, eps)
  (eps 0.05 dB, 0.002, 0.005, 0.003), the mean change over recordings >= -eps/2, turn_jump <= base max + 0.1.
Exit code 0 when everything passes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def _j(p: Path) -> dict:
    return json.loads(p.read_text())


def _yaw_deg(T: np.ndarray) -> float:
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


def _grad_energy(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float(np.mean(gx * gx + gy * gy))


def gate_inspect(a: Path, b: Path, psnr_floor: float) -> list[tuple[str, bool, str]]:
    ra, rb = _j(a / "run.json"), _j(b / "run.json")
    rows = []

    def add(name, ok, detail=""):
        rows.append((name, bool(ok), detail))

    ea, eb = ra.get("processing", {}).get("device_estimate"), rb.get("processing", {}).get("device_estimate")
    add("device", ra.get("device") == rb.get("device"), f"{ra.get('device')} / {rb.get('device')}")
    if ea and eb:
        sa, sb = ea["size_mm"], eb["size_mm"]
        add("size L/W/T", abs(sa[0] - sb[0]) <= 0.05 and abs(sa[1] - sb[1]) <= 0.05 and abs(sa[2] - sb[2]) <= 0.02, f"{sa} / {sb}")
        add("corner radius", abs((ea.get("corner_radius") or 0) - (eb.get("corner_radius") or 0)) <= 0.01,
            f"{ea.get('corner_radius')} / {eb.get('corner_radius')}")
    for pa, pb in zip(ra["passes"], rb["passes"]):
        n = pa["name"]
        Ta = np.asarray(_j(a / "passes" / n / "registration.json")["T_world_cad"], float)
        Tb = np.asarray(_j(b / "passes" / n / "registration.json")["T_world_cad"], float)
        dy = abs((_yaw_deg(Ta) - _yaw_deg(Tb) + 180) % 360 - 180)
        add(f"[{n}] same twin", dy < 1.0, f"|delta yaw| {dy:.3f} deg")
        poa, pob = _j(a / "passes" / n / "poses.json"), _j(b / "passes" / n / "poses.json")
        ka, kb = poa["poses"], pob["poses"]
        common = sorted(set(ka) & set(kb), key=int)
        if common:
            ia, ib = np.linalg.inv(Ta), np.linalg.inv(Tb)
            d = [np.linalg.norm((ia @ np.asarray(ka[k]["T_world_cam"]))[:3, 3] - (ib @ np.asarray(kb[k]["T_world_cam"]))[:3, 3]) for k in common]
            add(f"[{n}] camera centres", np.median(d) <= 0.05 and max(d) <= 0.3, f"p50 {np.median(d):.4f} max {max(d):.4f} mm ({len(common)} keyframes)")
        else:
            add(f"[{n}] camera centres", False, "no common keyframes")
        ma, mb = pa.get("registration", {}).get("median_px"), pb.get("registration", {}).get("median_px")
        if ma is not None and mb is not None:
            add(f"[{n}] registration px", mb <= ma + 0.02, f"{ma:.4f} / {mb:.4f}")
        ia_, ib_ = (pa.get("mask_iou") or {}).get("iou_p50"), (pb.get("mask_iou") or {}).get("iou_p50")
        if ia_ is not None and ib_ is not None:
            add(f"[{n}] mask IoU p50", ib_ >= ia_ - 0.002, f"{ia_} / {ib_}")
    ta, tb = cv2.imread(str(a / "bundle" / "texture.jpg")), cv2.imread(str(b / "bundle" / "texture.jpg"))
    if ta is not None and tb is not None and ta.shape == tb.shape:
        e = np.mean((ta.astype(np.float64) - tb.astype(np.float64)) ** 2)
        ps = float("inf") if e == 0 else 10 * math.log10(255.0 ** 2 / e)
        add("texture PSNR", ps >= psnr_floor, f"{ps:.2f} dB (floor {psnr_floor})")
        ga, gb = _grad_energy(ta), _grad_energy(tb)
        add("texture gradient energy", gb >= 0.99 * ga, f"{ga:.2f} / {gb:.2f}")
    else:
        add("texture", False, "missing or different size")
    ca, cb = ra["coverage"]["overall"], rb["coverage"]["overall"]
    add("coverage", abs(ca - cb) <= 0.001, f"{ca:.4f} / {cb:.4f}")
    da, db = ra.get("defects", []), rb.get("defects", [])
    used, unmatched = set(), []
    for x in da:
        best = None
        for k, y in enumerate(db):
            if k in used or y["unwrap"]["chart"] != x["unwrap"]["chart"] or y["type"] != x["type"]:
                continue
            dist = math.hypot(x["unwrap"]["u"] - y["unwrap"]["u"], x["unwrap"]["v"] - y["unwrap"]["v"])
            if dist <= 1.0 and (best is None or dist < best[1]):
                best = (k, dist)
        if best is None:
            unmatched.append(f"lost {x['type']} d{x['id']}")
            continue
        y = db[best[0]]
        used.add(best[0])
        if abs(y["score"] - x["score"]) > 0.1 * max(abs(x["score"]), 1e-6) or y["confidence"] != x["confidence"]:
            unmatched.append(f"d{x['id']} score {x['score']} -> {y['score']}, {x['confidence']} -> {y['confidence']}")
    new = [f"new {y['type']} d{y['id']}" for k, y in enumerate(db) if k not in used]
    add("defects one to one", not unmatched and not new, "; ".join(unmatched + new) or f"{len(da)} matched")
    nda = sum(len(v) for v in (ra.get("design_elements") or {}).values() if isinstance(v, list))
    ndb = sum(len(v) for v in (rb.get("design_elements") or {}).values() if isinstance(v, list))
    add("design elements", nda == ndb, f"{nda} / {ndb}")
    return rows


def gate_synth(pairs: list[tuple[Path, Path]]) -> list[tuple[str, bool, str]]:
    rows = []
    for a, b in pairs:
        ea, eb = _j(a / "eval.json"), _j(b / "eval.json")
        fa, fb = ea["defects"], eb["defects"]
        rows.append((f"{b.name} defects", fb["found"] >= fa["found"] and fb["false_alarms"] <= fa["false_alarms"],
                     f"{fa['found']}/{fa['truth']}·{fa['false_alarms']} -> {fb['found']}/{fb['truth']}·{fb['false_alarms']}"))
        for k in ea.get("poses", {}):
            pa, pb = ea["poses"][k], eb["poses"].get(k)
            if pb is None:
                continue
            ok = (pb["rot_deg_median"] <= 1.1 * pa["rot_deg_median"] + 0.01 and pb["pos_mm_median"] <= 1.1 * pa["pos_mm_median"] + 0.02)
            rows.append((f"{b.name} [{k}] camera error", ok, f"{pa['rot_deg_median']:.3f} deg {pa['pos_mm_median']:.3f} mm -> "
                                                            f"{pb['rot_deg_median']:.3f} deg {pb['pos_mm_median']:.3f} mm"))
    return rows


EPS = {"psnr_g": 0.05, "ssim_g": 0.002, "hf_ncc": 0.005, "lpips_g": 0.003}


def _scores(dirs: list[Path]) -> dict:
    """{(rec, cand): {metric: [values over runs]}} from compare folders (``<dir>/<rec>/index.json``)."""
    out: dict = {}
    for d in dirs:
        for idx in d.glob("*/index.json"):
            j = _j(idx)
            for c in j.get("candidates", []):
                s = c.get("summary", {})
                rec = out.setdefault((idx.parent.name, c["id"]), {})
                for k in list(EPS) + ["turn_jump"]:
                    if s.get(k) is not None:
                        rec.setdefault(k, []).append(float(s[k]))
    return out


def gate_real(base: list[Path], new: list[Path]) -> list[tuple[str, bool, str]]:
    A, B = _scores(base), _scores(new)
    rows, deltas = [], {k: [] for k in EPS}
    for key in sorted(set(A) & set(B)):
        a, b = A[key], B[key]
        for k, eps in EPS.items():
            if k not in a or k not in b:
                continue
            am, ar, bm = float(np.mean(a[k])), float(np.ptp(a[k])) if len(a[k]) > 1 else 0.0, float(np.mean(b[k]))
            tol = max(ar, eps)
            ok = bm <= am + tol if k == "lpips_g" else bm >= am - tol
            deltas[k].append((am - bm) if k == "lpips_g" else (bm - am))
            rows.append((f"{key[0]} {key[1]} {k}", ok, f"{am:.4f} (range {ar:.4f}, n {len(a[k])}) -> {bm:.4f}"))
        if "turn_jump" in a and "turn_jump" in b:
            rows.append((f"{key[0]} {key[1]} turn_jump", max(b["turn_jump"]) <= max(a["turn_jump"]) + 0.1,
                         f"{max(a['turn_jump']):.2f} -> {max(b['turn_jump']):.2f}"))
    for k, v in deltas.items():
        if v:
            rows.append((f"mean change {k}", float(np.mean(v)) >= -EPS[k] / 2, f"{float(np.mean(v)):+.4f} over {len(v)}"))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect")
    i.add_argument("base")
    i.add_argument("new")
    i.add_argument("--psnr-floor", type=float, default=40.0)
    s = sub.add_parser("synth")
    s.add_argument("runs", nargs="+", help="base new [base new ...]")
    r = sub.add_parser("real")
    r.add_argument("--base", nargs="+", required=True)
    r.add_argument("--new", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "inspect":
        rows = gate_inspect(Path(a.base), Path(a.new), a.psnr_floor)
    elif a.cmd == "synth":
        p = [Path(x) for x in a.runs]
        rows = gate_synth(list(zip(p[0::2], p[1::2])))
    else:
        rows = gate_real([Path(x) for x in a.base], [Path(x) for x in a.new])
    for name, ok, detail in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    allok = all(ok for _, ok, _ in rows)
    print("GATE PASS" if allok else "GATE FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
