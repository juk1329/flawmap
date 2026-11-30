#!/usr/bin/env bash
# One evaluation job of the 2026-11-29 work (run by scripts/timing/queue_eval.sh), with a frozen copy
# of the code so the repository can be edited while it runs.
#   bash scripts/timing/job_eval.sh <code dir> <out dir> <kind> <args...>
# Kinds (pass args are back=/abs/recording or screen=/abs/recording, all paths absolute):
#   stray   <passes...>            inspection, then the realistic view (--keep-work), as the service does
#   inspect <passes...>            inspection only
#   holdout <passes...>            inspection only, with --holdout blocks (the base of `flawmap compare`)
#   nudge   <mm> <passes...>       inspection only, the device pose moved <mm> along x (FLAWMAP_TEST_NUDGE_MM):
#                                  how far the outputs move for a negligible change (the gate's tolerance floor)
#   compare <run> <pass index>     flawmap compare --candidates c1,c7 --refit into <out dir> (held-out frames)
#   synth   <device> <passes...>   inspection with --device <device>, then flawmap.synth.evaluate (<out>/eval.json)
# Writes <out dir>/timing_job.json (wall seconds, exit codes) and load samples to runs/t1129/load/<name>.csv.
# Extra environment for the job (e.g. FLAWMAP_SLOW=...) is passed through by the caller.
set -u
code=$1; out=$2; kind=$3; shift 3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${CONDA_BASE:-$HOME/anaconda3}/etc/profile.d/conda.sh"
conda activate env_isaaclab
export PYTHONPATH="$code"
cd "$code"
name=$(basename "$out")
mkdir -p "$ROOT/runs/t1129/load" "$out"
sid=$(ps -o sid= -p $$ | tr -d ' ')
bash "$ROOT/scripts/timing/load_sampler.sh" "$ROOT/runs/t1129/load/$name.csv" "$sid" 5 &
inputs="$*"
pa=()
t0=$(date +%s.%N)
rc1=0; rc2=-1
case "$kind" in
  stray|inspect|holdout)
    for p in "$@"; do pa+=(--pass "$p"); done
    extra=()
    [ "$kind" = holdout ] && extra=(--holdout blocks)
    python -m flawmap.cli run --device auto "${pa[@]}" "${extra[@]}" --out "$out"; rc1=$?
    ;;
  nudge)
    mm=$1; shift
    for p in "$@"; do pa+=(--pass "$p"); done
    FLAWMAP_TEST_NUDGE_MM="$mm" python -m flawmap.cli run --device auto "${pa[@]}" --out "$out"; rc1=$?
    ;;
  compare)
    python -m flawmap.cli compare --base-run "$1" --candidates c1,c7 --pass-index "$2" --out "$out" --refit --round "$name"; rc1=$?
    ;;
  synth)
    dev=$1; shift
    for p in "$@"; do pa+=(--pass "$p"); done
    python -m flawmap.cli run --device "$dev" "${pa[@]}" --out "$out"; rc1=$?
    if [ "$rc1" = 0 ]; then
      python -m flawmap.synth.evaluate "$out" "${pa[@]}" > "$out/eval.txt" 2>&1; rc2=$?
    fi
    ;;
  *)
    echo "unknown kind: $kind"; exit 2 ;;
esac
t1=$(date +%s.%N)
if [ "$kind" = stray ] && [ "$rc1" = 0 ]; then
  python -m flawmap.cli realistic "$out" --keep-work; rc2=$?
fi
t2=$(date +%s.%N)
python - "$out" "$t0" "$t1" "$t2" "$rc1" "$rc2" "$code" "$kind" "$inputs" "${FLAWMAP_SLOW:-}" <<'PY'
import json, sys, pathlib
out, t0, t1, t2, rc1, rc2, code, kind, inputs, slow = sys.argv[1:]
p = pathlib.Path(out); p.mkdir(parents=True, exist_ok=True)
json.dump({"inspection_s": round(float(t1) - float(t0), 1), "realistic_s": round(float(t2) - float(t1), 1),
           "total_s": round(float(t2) - float(t0), 1), "rc_inspection": int(rc1), "rc_realistic": int(rc2),
           "code": code, "kind": kind, "inputs": inputs, "flawmap_slow": slow, "start_epoch": float(t0)},
          open(p / "timing_job.json", "w"), indent=1)
PY
echo "job $name ($kind): rc $rc1 / $rc2, $(python -c "print(round($t2-$t0))") s"
