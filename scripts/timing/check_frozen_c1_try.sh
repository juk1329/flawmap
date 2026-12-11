#!/usr/bin/env bash
# The realistic view built twice by the same code on the same, frozen C1: first with the named switches off
# (FLAWMAP_SLOW=<names>; trial switches are off anyway), then on (FLAWMAP_TRY=<names>), so whatever they
# change after C1 shows (residual views, choice of settings, turntable check, export). The 11-26 version, check_frozen_c1.sh, compares two
# code folders instead.
#
#   bash scripts/timing/check_frozen_c1_try.sh <run with kept work> <code dir> <out dir> <FLAWMAP_TRY names>
#   e.g. runs/t1126_fast_ipad_cc53 . runs/t1129/check/frozen_cc53 c7viewthreads,c7gpu
#
# Run it under scripts/with_memory_guard.sh, one heavy job at a time.
set -u
run=$(realpath "$1"); code=$(realpath "$2"); out=$(realpath -m "$3"); try=$4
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
  t=""; sl=$try; [ "$ver" = new ] && t=$try && sl=""
  echo "$(date '+%F %T') $ver: flawmap realistic (FLAWMAP_TRY=$t FLAWMAP_SLOW=$sl)"
  t0=$(date +%s)
  (cd "$code" && FLAWMAP_TRY="$t" FLAWMAP_SLOW="$sl" PYTHONPATH="$code" python -m flawmap.cli realistic "$out/$ver" --keep-work) > "$out/$ver.log" 2>&1
  echo "$(date '+%F %T') $ver: rc $? in $(( $(date +%s) - t0 )) s"
done
cd "$ROOT"
python scripts/timing/compare_runs.py "$out/old" "$out/new" --json "$out/compare.json" | tail -4
python - "$out" <<'PY'
import hashlib, json, sys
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
for ver in ("old", "new"):
    idx = json.loads((out / ver / "bundle" / "real" / "index.json").read_text())
    for f in idx.get("faces", []):
        print(ver, f.get("face"), {k: v for k, v in (f.get("steps_s") or {}).items()})
PY
