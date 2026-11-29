"""Are two runs of the same input the same result? (the equivalence check of the 2026-11-26 speed work)

    python scripts/timing/compare_runs.py <run A> <run B> [--json out.json] [--max 20]

Compares, ignoring wall-clock fields (seconds, timing, dates, code version):
- run.json (device, size fit, coverage, advice, defect list, pass reports),
- passes/<name>/poses.json and registration.json (numbers: largest absolute difference),
- every file of the bundle (sha256; for images also the largest pixel difference and PSNR),
- the realistic view (bundle/real: index, manifests, per-view files).
Prints one line per item: SAME, or DIFF with what differs, then one verdict per part:
- inspection: everything but the realistic view; the same run twice gives the same bits (2026-11-26);
- realistic: the settings chosen per face (fade, beta, view spacing) and the files under bundle/real,
  whose C1 training differs from run to run (CUDA atomics), so its files are judged by their PSNR
  against the same code run twice.
Keys that record which work was done (WORK_KEYS) are shown as WORK lines and not counted.
Exit code 0 when everything is the same.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

IGNORE_KEYS = {"seconds", "timing_s", "made", "train_s", "c1_seconds", "steps_s", "version", "start_epoch", "inspection",
               "total_s", "inspection_s", "realistic_s", "code", "input_sha256"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
# records of the work done, which a speed change may change on purpose: processing.device_estimate.passes_posed
# lists the recordings posed for the size fit, and "sizeskip" (flawmap/utils/speed.py) poses only those
# whose top height was measured, the only ones the fit uses (2026-11-26)
WORK_KEYS = {"passes_posed"}
# keys of defects.json that the realistic stage adds
REAL_KEYS = ("defects.json/realistic", "defects.json/bundle_version")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def json_diff(a, b, path: str = "", out: list | None = None, tol: float = 0.0, work: list | None = None) -> list:
    """Differences between two JSON values (paths and both values), skipping IGNORE_KEYS; differences
    under WORK_KEYS go to ``work`` instead."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE_KEYS:
                continue
            if k in WORK_KEYS:
                if work is not None and a.get(k, "<missing>") != b.get(k, "<missing>"):
                    work.append((f"{path}/{k}", a.get(k, "<missing>"), b.get(k, "<missing>")))
                continue
            if k not in a or k not in b:
                out.append((f"{path}/{k}", a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                json_diff(a[k], b[k], f"{path}/{k}", out, tol, work)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((f"{path}[len]", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            json_diff(x, y, f"{path}[{i}]", out, tol, work)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if a != b and not (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            if abs(a - b) > tol:
                out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def max_abs_numeric(a, b) -> float | None:
    """Largest absolute difference over the numbers of two same-shaped JSON values (None if shapes differ)."""
    try:
        fa = np.asarray(_flat(a), float)
        fb = np.asarray(_flat(b), float)
    except (TypeError, ValueError):
        return None
    if fa.shape != fb.shape:
        return None
    if fa.size == 0:
        return 0.0
    d = np.abs(fa - fb)
    return float(np.nanmax(d)) if np.isfinite(d).any() else 0.0


def _flat(v):
    if isinstance(v, dict):
        return [x for k in sorted(v) if k not in IGNORE_KEYS for x in _flat(v[k])]
    if isinstance(v, list):
        return [x for e in v for x in _flat(e)]
    if isinstance(v, bool) or v is None:
        return [float(bool(v))]
    if isinstance(v, (int, float)):
        return [float(v)]
    return []


def image_psnr(pa: Path, pb: Path) -> tuple[str, float | None]:
    """A line about how two images differ, and their PSNR (dB; None if they cannot be compared)."""
    import cv2

    a = cv2.imread(str(pa), cv2.IMREAD_UNCHANGED)
    b = cv2.imread(str(pb), cv2.IMREAD_UNCHANGED)
    if a is None or b is None:
        return "unreadable", None
    if a.shape != b.shape:
        return f"shape {a.shape} vs {b.shape}", None
    d = np.abs(a.astype(np.int32) - b.astype(np.int32))
    mse = float(np.mean(d.astype(np.float64) ** 2))
    psnr = float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
    return (f"max |diff| {int(d.max())}, pixels differing {float(np.mean(d.max(axis=-1) > 0) if d.ndim == 3 else np.mean(d > 0)):.4%}, "
            f"PSNR {psnr:.1f} dB"), psnr


def image_diff(pa: Path, pb: Path) -> str:
    return image_psnr(pa, pb)[0]


def compare(a: Path, b: Path, max_lines: int = 20) -> tuple[list[dict], bool]:
    rows, same = [], True

    def add(item: str, ok: bool, detail: str = "", part: str = "inspection") -> None:
        nonlocal same
        same &= ok
        rows.append({"item": item, "same": ok, "detail": detail, "part": part})

    def add_work(item: str, work: list) -> None:
        if work:
            rows.append({"item": item, "same": True, "work": True, "part": "inspection",
                         "detail": "; ".join(f"{p}: {x!r} -> {y!r}" for p, x, y in work)[:600]})

    # run.json
    ra, rb = (json.loads((p / "run.json").read_text()) for p in (a, b))
    for key in ("device", "device_name", "coverage", "advice", "defects", "passes", "processing", "outline", "texture",
                "design_elements", "suppressed_symmetric", "suppressed_border", "frame_regions_not_reported", "realistic"):
        if key not in ra and key not in rb:
            continue
        work: list = []
        part = "realistic" if key == "realistic" else "inspection"
        if key == "realistic":
            # the settings chosen per face are the result; web_mb follows the bytes of the files
            fa, fb = ((r.get("realistic") or {}).get("faces", []) for r in (ra, rb))
            d = json_diff([f.get("choice") for f in fa], [f.get("choice") for f in fb], "realistic/choice")
            d += json_diff([{k: v for k, v in f.items() if k not in ("choice", "web_mb")} for f in fa],
                           [{k: v for k, v in f.items() if k not in ("choice", "web_mb")} for f in fb], "realistic/faces")
            d += json_diff({k: v for k, v in (ra.get(key) or {}).items() if k != "faces"},
                           {k: v for k, v in (rb.get(key) or {}).items() if k != "faces"}, "realistic")
        else:
            d = json_diff(ra.get(key), rb.get(key), key, work=work)
        add(f"run.json:{key}", not d, "; ".join(f"{p}: {x!r} -> {y!r}" for p, x, y in d[:max_lines])[:1500], part)
        add_work(f"run.json:{key}", work)
    # poses and registration
    for pdir in sorted((a / "passes").glob("*")):
        for f in ("poses.json", "registration.json"):
            fa, fb = pdir / f, b / "passes" / pdir.name / f
            if not fa.exists():
                continue
            if not fb.exists():
                add(f"passes/{pdir.name}/{f}", False, "missing in B")
                continue
            ja, jb = json.loads(fa.read_text()), json.loads(fb.read_text())
            d = json_diff(ja, jb, f)
            m = max_abs_numeric(ja, jb)
            add(f"passes/{pdir.name}/{f}", not d, "" if not d else f"{len(d)} values differ, largest |diff| {m}")
    # bundle files: bundle/real/ is the realistic view, the rest the inspection
    fa_all = {p.relative_to(a / "bundle") for p in (a / "bundle").rglob("*") if p.is_file()}
    fb_all = {p.relative_to(b / "bundle") for p in (b / "bundle").rglob("*") if p.is_file()}
    is_real = lambda rel: rel.parts[0] == "real"  # noqa: E731
    for part in ("inspection", "realistic"):
        only = sorted(x for x in fa_all ^ fb_all if is_real(x) == (part == "realistic"))
        if only:
            add(f"bundle:file list ({part})", False, f"{len(only)} files only in one run, e.g. {[str(x) for x in only[:6]]}", part)
    diff_files = {"inspection": [], "realistic": []}
    psnrs, n_real = [], 0
    work: list = []
    for rel in sorted(fa_all & fb_all):
        pa, pb = a / "bundle" / rel, b / "bundle" / rel
        part = "realistic" if is_real(rel) else "inspection"
        n_real += part == "realistic"
        if sha(pa) == sha(pb):
            continue
        if rel.suffix == ".json":
            d = json_diff(json.loads(pa.read_text()), json.loads(pb.read_text()), str(rel), work=work)
            if rel.name == "defects.json":
                real_d = [x for x in d if x[0].startswith(REAL_KEYS)]
                d = [x for x in d if not x[0].startswith(REAL_KEYS)]
                if real_d:
                    diff_files["realistic"].append(f"{rel}: " + "; ".join(f"{p}: {x!r} -> {y!r}" for p, x, y in real_d[:4])[:600])
            if not d:
                continue
            diff_files[part].append(f"{rel}: " + "; ".join(f"{p}: {x!r} -> {y!r}" for p, x, y in d[:4])[:600])
        elif rel.suffix.lower() in IMAGE_EXT:
            line, psnr = image_psnr(pa, pb)
            diff_files[part].append(f"{rel}: {line}")
            if part == "realistic" and psnr is not None:
                psnrs.append(psnr)
        else:
            diff_files[part].append(f"{rel}: bytes differ")
    for part in ("inspection", "realistic"):
        df = diff_files[part]
        if part == "realistic" and not n_real and not df:
            continue
        detail = " | ".join(df[:max_lines]) + (f" | ... {len(df)} files" if len(df) > max_lines else "")
        if part == "realistic" and df:
            head = f"{len(df)} of {n_real} files differ" + (
                f", image PSNR min {min(psnrs):.1f} dB median {float(np.median(psnrs)):.1f} dB" if psnrs else "")
            detail = f"{head} | {detail}"
        add(f"bundle:file contents ({part})", not df, detail, part)
    add_work("bundle:file contents", work)
    return rows, same


def verdict(rows: list[dict]) -> dict:
    """Per part: same or not, and for the realistic view whether the chosen settings are the same and
    the smallest image PSNR of its files."""
    out = {}
    for part in ("inspection", "realistic"):
        rs = [r for r in rows if r.get("part") == part and not r.get("work")]
        if not rs:
            continue
        out[part] = {"same": all(r["same"] for r in rs), "differs": [r["item"] for r in rs if not r["same"]]}
    real = [r for r in rows if r["item"] == "run.json:realistic"]
    if real and "realistic" in out:
        out["realistic"]["settings_same"] = "realistic/choice" not in real[0]["detail"]
        files = [r for r in rows if r["item"] == "bundle:file contents (realistic)"]
        if files and "PSNR min" in files[0]["detail"]:
            out["realistic"]["psnr_min_db"] = float(files[0]["detail"].split("PSNR min ")[1].split(" dB")[0])
            out["realistic"]["psnr_median_db"] = float(files[0]["detail"].split(" median ")[1].split(" dB")[0])
    out["work"] = [f"{r['item']}: {r['detail']}" for r in rows if r.get("work")]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json")
    ap.add_argument("--max", type=int, default=20)
    args = ap.parse_args()
    rows, same = compare(Path(args.a), Path(args.b), args.max)
    for r in rows:
        print(f"{'WORK' if r.get('work') else 'SAME' if r['same'] else 'DIFF'}  {r['item']}" + (f"  {r['detail']}" if r["detail"] else ""))
    v = verdict(rows)
    for part in ("inspection", "realistic"):
        if part in v:
            extra = "" if part == "inspection" else f" (settings {'same' if v[part].get('settings_same') else 'DIFFERENT'}" + \
                (f", image PSNR min {v[part]['psnr_min_db']:.1f} / median {v[part]['psnr_median_db']:.1f} dB" if "psnr_min_db" in v[part] else "") + ")"
            print(f"{part}: {'SAME' if v[part]['same'] else 'DIFFERENT'}{extra}")
    print("ALL SAME" if same else "DIFFERENT")
    if args.json:
        Path(args.json).write_text(json.dumps({"a": args.a, "b": args.b, "same": same, "rows": rows}, indent=1, ensure_ascii=False))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
