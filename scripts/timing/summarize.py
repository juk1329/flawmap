"""One table of the timed runs (scripts/timing/job.sh): wall time of the inspection and the realistic
view, the stages inside them, frames, and the load they ran under.

    python scripts/timing/summarize.py <prefix> [--out runs/t1126/timing_<prefix>]   e.g. t1126_base

Reads runs/<prefix>_<name>/timing_job.json, run.json (timing_s, realistic.faces[].steps_s) and
runs/t1126/load/<prefix>_<name>.csv. Writes <out>.json and <out>.md.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_stats(path: Path, t0: float | None = None, t1: float | None = None) -> dict:
    """Median and maximum of the load samples between ``t0`` and ``t1`` (epoch seconds; the job's own
    time: the first sampler version went on sampling after its job had ended)."""
    if not path.exists():
        return {}
    rows = list(csv.DictReader(path.open()))
    if t0 is not None and t1 is not None:
        rows = [r for r in rows if r.get("epoch") and t0 <= float(r["epoch"]) <= t1]

    def col(k):
        v = [float(r[k]) for r in rows if r.get(k) not in (None, "", "None")]
        return np.asarray(v) if v else np.zeros(0)

    out = {}
    for k, name in (("load1", "load1"), ("job_cpu_pct", "job_cpu_pct"), ("job_rss_mb", "job_rss_mb"), ("gpu_util_pct", "gpu_util_pct"),
                    ("gpu_mem_mb", "gpu_mem_mb"), ("job_gpu_mem_mb", "job_gpu_mem_mb")):
        a = col(k)
        if len(a):
            out[name] = {"p50": round(float(np.median(a)), 1), "max": round(float(a.max()), 1)}
    return out


def one(run: Path, name: str, prefix: str) -> dict | None:
    tj = run / "timing_job.json"
    if not tj.exists():
        return None
    job = json.loads(tj.read_text())
    rec = {"name": name, **{k: job.get(k) for k in ("inspection_s", "realistic_s", "total_s", "rc_inspection", "rc_realistic")}}
    rj = run / "run.json"
    if rj.exists():
        rep = json.loads(rj.read_text())
        t = rep.get("timing_s", {})
        rec["timing_s"] = t
        rec["frames"] = [p.get("n_frames") for p in rep.get("passes", [])]
        rec["keyframes"] = [p.get("n_keyframes") for p in rep.get("passes", [])]
        rec["defects"] = len(rep.get("defects", []))
        rec["coverage"] = (rep.get("coverage") or {}).get("overall")
        rec["device"] = rep.get("device_name")
        real = rep.get("realistic") or {}
        rec["realistic_faces"] = [{k: f.get(k) for k in ("face", "seconds", "steps_s", "web_mb")} for f in real.get("faces", [])]
        rec["realistic_failed"] = real.get("failed", [])
    t0 = job.get("start_epoch")
    rec["load"] = load_stats(ROOT / "runs" / "t1126" / "load" / f"{prefix}_{name}.csv", t0, None if t0 is None else t0 + (job.get("total_s") or 0))
    return rec


def fmt_s(x) -> str:
    return "—" if x is None else f"{x:.0f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "runs" / "t1126" / f"timing_{a.prefix}"
    rows = []
    for run in sorted((ROOT / "runs").glob(f"{a.prefix}_*")):
        r = one(run, run.name[len(a.prefix) + 1:], a.prefix)
        if r:
            rows.append(r)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    lines = ["| 실행 | 프레임 | 검사 s | 실물처럼 보기 s | 합계 분 | 하자 | 부하 p50 | 검사 안 (s) | 실물처럼 보기 안 (s, 면별) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t = r.get("timing_s", {})
        pre = "+".join(fmt_s(t.get(k)) for k in ("pre_decode", "pre_locate", "pre_size_prepare", "pre_size_fit") if t.get(k) is not None)
        inside = (f"앞 {pre}; " if pre else "") + ", ".join(f"{k[6:]} {v:.0f}" for k, v in t.items() if k.startswith("stage_") and isinstance(v, (int, float)))
        faces = "; ".join(f"{f['face']} {fmt_s(f.get('seconds'))}" + (" (" + ", ".join(f"{k} {v:.0f}" for k, v in (f.get('steps_s') or {}).items()) + ")" if f.get("steps_s") else "")
                          for f in r.get("realistic_faces", []))
        lines.append(f"| {r['name']} | {'+'.join(str(x) for x in r.get('frames', []))} | {fmt_s(r.get('inspection_s'))} | {fmt_s(r.get('realistic_s'))} | "
                     f"{(r.get('total_s') or 0) / 60:.1f} | {r.get('defects', '—')} | {r.get('load', {}).get('load1', {}).get('p50', '—')} | {inside} | {faces} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
