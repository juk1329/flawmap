#!/usr/bin/env bash
# job.sh with the mesh prototype added (kind "mesh"); a separate file so a running job.sh is never edited.
# One timed end-to-end processing (inspection, then the realistic view), as the service does it,
# with a frozen copy of the code (so the repository can be edited while it runs).
#   bash scripts/timing/job_mesh.sh <code dir> <out dir> stray <pass args...>     e.g. back=/abs/rec screen=/abs/rec2
#   bash scripts/timing/job_mesh.sh <code dir> <out dir> uco3d <sequence name>
#   bash scripts/timing/job_mesh.sh <code dir> <out dir> mesh back=/abs/rec          (flawmap run --shape mesh)
# <code dir> holds a copy of the `flawmap` package (runs/t1126/code_base); all paths absolute.
# Writes <out dir>/timing_job.json (wall seconds of both steps, exit codes) and the load samples
# to runs/t1126/load/<name>.csv. The realistic view keeps its work folder (C1/C7 artifacts) for the
# later frozen-C1 comparison (--keep-work).
set -u
code=$1; out=$2; kind=$3; shift 3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${CONDA_BASE:-$HOME/anaconda3}/etc/profile.d/conda.sh"
conda activate env_isaaclab
export PYTHONPATH="$code"
cd "$code"
name=$(basename "$out")
mkdir -p "$ROOT/runs/t1126/load"
sid=$(ps -o sid= -p $$ | tr -d ' ')
bash "$ROOT/scripts/timing/load_sampler.sh" "$ROOT/runs/t1126/load/$name.csv" "$sid" 5 &
t0=$(date +%s.%N)
if [ "$kind" = "uco3d" ]; then
  python -m flawmap.cli uco3d "$1" --data "$ROOT/data/datasets/uco3d" --out "$out"
  rc1=$?
elif [ "$kind" = "mesh" ]; then
  # the capture's own shape (prototype): one pass, no realistic view
  python -m flawmap.cli run --device auto --shape mesh --pass "$1" --out "$out"
  rc1=$?
elif [ "$kind" = "meshp" ]; then
  # the same with the plate run's drift-corrected poses ($2: that run's folder)
  python -m flawmap.cli run --device auto --shape mesh --pass "$1" --poses-from "$2" --out "$out"
  rc1=$?
else
  args=()
  for p in "$@"; do args+=(--pass "$p"); done
  python -m flawmap.cli run --device auto "${args[@]}" --out "$out"
  rc1=$?
fi
t1=$(date +%s.%N)
rc2=-1
if [ "$rc1" = "0" ] && [ "$kind" != "mesh" ] && [ "$kind" != "meshp" ]; then
  python -m flawmap.cli realistic "$out" --keep-work
  rc2=$?
fi
t2=$(date +%s.%N)
python - "$out" "$t0" "$t1" "$t2" "$rc1" "$rc2" "$code" "$kind" "$*" <<'PY'
import json, sys, pathlib
out, t0, t1, t2, rc1, rc2, code, kind, inputs = sys.argv[1:]
p = pathlib.Path(out); p.mkdir(parents=True, exist_ok=True)
json.dump({"inspection_s": round(float(t1) - float(t0), 1), "realistic_s": round(float(t2) - float(t1), 1),
           "total_s": round(float(t2) - float(t0), 1), "rc_inspection": int(rc1), "rc_realistic": int(rc2),
           "code": code, "kind": kind, "inputs": inputs, "start_epoch": float(t0)}, open(p / "timing_job.json", "w"), indent=1)
PY
echo "job $name: inspection rc $rc1, realistic rc $rc2, $(python -c "print(round($t2-$t0))") s"
