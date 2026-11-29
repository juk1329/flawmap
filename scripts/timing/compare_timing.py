"""Before and after: the timed runs of two prefixes side by side, with the equivalence check of each pair.

    python scripts/timing/compare_timing.py t1126_base t1126_fast [--out runs/t1126/<base>_vs_<new>] [--no-equal]

For every name present under both prefixes:
- wall time of the inspection and the realistic view, their total and the ratio. When the base was run
  twice (``<base>_<name>_r2``, the same code again), the faster of the two is the base: the
  conservative choice (the first ex3 base ran under other users' load, 2026-11-26);
- the load each ran under (load average p50);
- ``compare_runs.compare`` of the two results, one verdict per part: the inspection (must be the same
  bits) and the realistic view (settings chosen, image PSNR of its files);
- for a base run twice, the same check between the two base runs: the run-to-run noise to judge the
  realistic view's differences against.
Writes <out>.md and <out>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "timing"))

from compare_runs import compare, verdict  # noqa: E402
from summarize import one  # noqa: E402


def check(a: Path, b: Path) -> dict:
    rows, _ = compare(a, b, max_lines=4)
    v = verdict(rows)
    v["differs_detail"] = [f"{r['item']}: {r['detail'][:200]}" for r in rows if not r["same"]]
    return v


def realistic_text(v: dict) -> str:
    r = v.get("realistic")
    if not r:
        return "—"
    if r["same"]:
        return "같음"
    s = "설정 같음" if r.get("settings_same") else "**설정 다름**"
    if "psnr_min_db" in r:
        s += f", PSNR {r['psnr_min_db']:.0f}/{r['psnr_median_db']:.0f} dB"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--out")
    ap.add_argument("--no-equal", action="store_true", help="times only")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "runs" / "t1126" / f"{a.base}_vs_{a.new}"
    runs = ROOT / "runs"
    names = sorted(p.name[len(a.new) + 1:] for p in runs.glob(f"{a.new}_*") if (p / "timing_job.json").exists())
    rows = []
    for n in names:
        f = runs / f"{a.new}_{n}"
        bases = [p for p in (runs / f"{a.base}_{n}", runs / f"{a.base}_{n}_r2") if (p / "timing_job.json").exists()]
        if not bases:
            continue
        recs = {p: one(p, p.name[len(a.base) + 1:], a.base) for p in bases}
        b = min(bases, key=lambda p: recs[p].get("total_s") or float("inf"))
        rb, rf = recs[b], one(f, n, a.new)
        rec = {"name": n, "base_run": b.name, "frames": rf.get("frames"),
               "base": {k: rb.get(k) for k in ("inspection_s", "realistic_s", "total_s")},
               "new": {k: rf.get(k) for k in ("inspection_s", "realistic_s", "total_s")},
               "base_totals_s": {p.name: recs[p].get("total_s") for p in bases},
               "load_p50": [rb.get("load", {}).get("load1", {}).get("p50"), rf.get("load", {}).get("load1", {}).get("p50")]}
        tb, tf = rb.get("total_s") or 0, rf.get("total_s") or 0
        rec["ratio"] = round(tb / tf, 2) if tf else None
        if not a.no_equal:
            rec["check"] = check(b, f)
            if len(bases) == 2:
                rec["noise"] = check(bases[0], bases[1])
        rows.append(rec)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    lines = ["| 입력 | 프레임 | 검사 전→후 (s) | 실물처럼 보기 전→후 (s) | 합계 전→후 (분) | 배 | 부하 p50 전/후 | 검사 결과 | 실물처럼 보기 결과 | 같은 코드 두 번 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b, f = r["base"], r["new"]
        c, nz = r.get("check", {}), r.get("noise")
        insp = "—" if "inspection" not in c else ("같음" if c["inspection"]["same"] else "**다름**")
        if c.get("work"):
            insp += " (작업 기록 1항목)" if len(c["work"]) <= 2 else f" (작업 기록 {len(c['work'])}항목)"
        noise = "—" if not nz else ("검사 " + ("같음" if nz.get("inspection", {}).get("same") else "다름") + "; " + realistic_text(nz))
        base_note = "" if r["base_run"] == f"{a.base}_{r['name']}" else " (재측정)"
        lines.append(f"| {r['name']}{base_note} | {'+'.join(str(x) for x in (r['frames'] or []))} | {b['inspection_s']:.0f} → {f['inspection_s']:.0f} | "
                     f"{b['realistic_s']:.0f} → {f['realistic_s']:.0f} | {b['total_s'] / 60:.1f} → {f['total_s'] / 60:.1f} | {r['ratio']} | "
                     f"{r['load_p50'][0]} / {r['load_p50'][1]} | {insp} | {realistic_text(c)} | {noise} |")
    tb = sum(r["base"]["total_s"] for r in rows)
    tf = sum(r["new"]["total_s"] for r in rows)
    lines.append(f"| 합 | | | | {tb / 60:.1f} → {tf / 60:.1f} | {tb / tf:.2f} | | | | |" if tf else "")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for r in rows:
        for d in r.get("check", {}).get("differs_detail", [])[:4]:
            print(f"  {r['name']}: {d}")
        for w in r.get("check", {}).get("work", []):
            print(f"  {r['name']} (work record): {w[:200]}")


if __name__ == "__main__":
    main()
