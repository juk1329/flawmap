#!/usr/bin/env bash
# Runs timed jobs one after another (one heavy job at a time), each under the memory guard.
#   bash scripts/timing/queue.sh <code dir> <run prefix> <job list file>
# Job list: one job per line, "<name> stray back=/abs/rec [screen=/abs/rec2]" or "<name> uco3d <seq>";
# lines starting with # are skipped. Output: runs/<prefix>_<name>/. A job whose output folder
# already has timing_job.json is skipped (so a stopped queue can be started again).
set -u
code=$1; prefix=$2; list=$3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
while read -r name kind rest; do
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue;; esac
  out="$ROOT/runs/${prefix}_${name}"
  if [ -f "$out/timing_job.json" ]; then echo "$(date '+%F %T') skip $name (done)"; continue; fi
  echo "$(date '+%F %T') start $name ($kind $rest)"
  # shellcheck disable=SC2086
  bash scripts/with_memory_guard.sh bash scripts/timing/job_mesh.sh "$code" "$out" "$kind" $rest > "$ROOT/runs/t1126/logs/${prefix}_${name}.log" 2>&1
  echo "$(date '+%F %T') end $name: exit $? $(tail -1 "$ROOT/runs/t1126/logs/${prefix}_${name}.log")"
done < "$list"
echo "$(date '+%F %T') queue finished"
