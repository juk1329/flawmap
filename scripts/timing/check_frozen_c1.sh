#!/usr/bin/env bash
# The realistic view built by two code versions on the same, frozen C1 (the 2026-11-26 speed work).
# C1's training is not deterministic on CUDA, so end-to-end runs differ a little; with C1's kept
# artifact copied into both work folders, C7 reuses it (C7Hybrid.fit: c1.fitted()) and everything
# after C1 (residual views, choice of settings, turntable check, export) must come out the same bits.
#
#   bash scripts/timing/check_frozen_c1.sh <run with kept work> <old code dir> <new code dir> <out dir>
#   e.g. runs/t1126_base_ipad_cc53 runs/t1126/code_base runs/t1126/code_fast runs/t1126/check/frozen_cc53
#
# Makes <out dir>/{old,new}: run.json, passes/ and bundle/ (without real/) of the run, plus each
# recording's realistic/<rec>/c1; runs `flawmap realistic --keep-work` with each code version; then
# compares the two (scripts/timing/compare_runs.py, and the C7 work files byte for byte).
# Run it under scripts/with_memory_guard.sh, one heavy job at a time.
set -u
run=$(realpath "$1"); old=$(realpath "$2"); new=$(realpath "$3"); out=$(realpath -m "$4")
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${CONDA_BASE:-$HOME/anaconda3}/etc/profile.d/conda.sh"
conda activate env_isaaclab
for ver in old new; do
  d="$out/$ver"
  rm -rf "$d"; mkdir -p "$d/realistic"
  cp "$run/run.json" "$d/"
  [ -d "$run/passes" ] && cp -r "$run/passes" "$d/"
  rsync -a --exclude real "$run/bundle/" "$d/bundle/"
  for rec in "$run"/realistic/*/; do
    r=$(basename "$rec")
    mkdir -p "$d/realistic/$r"
    cp -r "$rec/c1" "$d/realistic/$r/"
  done
done
for ver in old new; do
  code=$old; [ "$ver" = new ] && code=$new
  echo "$(date '+%F %T') $ver: flawmap realistic with $code"
  t0=$(date +%s)
  (cd "$code" && PYTHONPATH="$code" python -m flawmap.cli realistic "$out/$ver" --keep-work) > "$out/$ver.log" 2>&1
  echo "$(date '+%F %T') $ver: rc $? in $(( $(date +%s) - t0 )) s"
done
cd "$ROOT"
python scripts/timing/compare_runs.py "$out/old" "$out/new" --json "$out/compare.json"
python - "$out" <<'PY'
import hashlib, sys
from pathlib import Path
out = Path(sys.argv[1])
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
n = diff = 0
for pa in sorted((out / "old" / "realistic").rglob("*")):
    if not pa.is_file() or "/c7/" not in str(pa) or pa.name == "fit.json":
        continue
    pb = out / "new" / pa.relative_to(out / "old")
    n += 1
    if not pb.exists() or h(pa) != h(pb):
        diff += 1
        if diff <= 10:
            print(f"C7 work file differs: {pa.relative_to(out / 'old')}")
print(f"C7 work files: {n - diff} of {n} the same bytes (fit.json holds seconds, left out)")
PY
