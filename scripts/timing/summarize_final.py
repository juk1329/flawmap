"""The 2026-11-30 final service-path timing (runs/t1129f_{A,B}_{input}_{k}, made by runs/t1129/final_chain.sh):
per run the inspection, realistic-view and total seconds with the machine's mean load (runs/t1129/load/<name>.csv),
then per input the median of A (old code) and B (new defaults) and the change.

    python scripts/timing/summarize_final.py [--md out.md]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_mean(name: str) -> float | None:
    p = ROOT / "runs" / "t1129" / "load" / f"{name}.csv"
    if not p.exists():
        return None
    vals = []
    with p.open() as f:
        for row in csv.DictReader(f):
            for k in ("load1", "load", "loadavg"):
                if k in row and row[k]:
                    try:
                        vals.append(float(row[k]))
                    except ValueError:
                        pass
                    break
    return round(statistics.mean(vals), 1) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md")
    a = ap.parse_args()
    rows = []
    for d in sorted((ROOT / "runs").glob("t1129f_*")):
        t = d / "timing_job.json"
        if not t.exists():
            continue
        j = json.loads(t.read_text())
        _, code, inp, k = d.name.split("_")
        rows.append({"name": d.name, "code": code, "input": inp, "k": k, "inspection": j.get("inspection_s"),
                     "realistic": j.get("realistic_s"), "total": j.get("total_s"), "load": load_mean(d.name),
                     "ok": j.get("rc_inspection") == 0 and j.get("rc_realistic") in (0, -1)})
    lines = ["| run | inspection s | realistic s | total s | mean load |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['inspection']} | {r['realistic']} | {r['total']} | {r['load']} |")
    lines += ["", "| input | A total (median) | B total (median) | change | A inspection / realistic | B inspection / realistic |",
              "|---|---|---|---|---|---|"]
    for inp in sorted({r["input"] for r in rows}):
        A = [r for r in rows if r["input"] == inp and r["code"] == "A" and r["ok"]]
        B = [r for r in rows if r["input"] == inp and r["code"] == "B" and r["ok"]]
        if not A or not B:
            continue
        med = lambda xs, k: statistics.median([x[k] for x in xs])
        ta, tb = med(A, "total"), med(B, "total")
        lines.append(f"| {inp} | {ta:.0f} s ({ta / 60:.1f} min) | {tb:.0f} s ({tb / 60:.1f} min) | {100 * (tb - ta) / ta:+.0f}% | "
                     f"{med(A, 'inspection'):.0f} / {med(A, 'realistic'):.0f} | {med(B, 'inspection'):.0f} / {med(B, 'realistic'):.0f} |")
    out = "\n".join(lines)
    print(out)
    if a.md:
        Path(a.md).write_text(out + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
