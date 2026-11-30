#!/usr/bin/env bash
# Runs evaluation jobs one after another (one heavy job at a time), each under the memory guard (2026-11-29).
#   bash scripts/timing/queue_eval.sh <code dir> <job list file>
# Job list: one job per line, "<name> <kind> <args...>" (kinds in scripts/timing/job_eval.sh); lines starting
# with # are skipped. A line may start with ENV=value words (e.g. "FLAWMAP_SLOW=all t1129x_cc53 stray ...").
# Output runs/<name>/, log runs/t1129/logs/<name>.log. A job whose folder already has timing_job.json is
# skipped, so a stopped queue can be started again. Before a timed kind (stray, inspect) the queue waits up to
# 30 min for an idle machine (no other GPU process, load average < 4) and notes in the log if it went on anyway.
set -u
code=$1; list=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p runs/t1129/logs
idle() {
  local n=0
  while [ $n -lt 360 ]; do
    local apps load
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
    read -r load _ < /proc/loadavg
    if [ "$apps" = "0" ] && awk -v l="$load" 'BEGIN { exit !(l < 4.0) }'; then echo "idle"; return; fi
    sleep 5; n=$((n + 1))
  done
  echo "busy (gpu apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .), load $(cut -d' ' -f1 /proc/loadavg))"
}
while read -r -a words; do
  [ ${#words[@]} -eq 0 ] && continue
  case "${words[0]}" in \#*) continue;; esac
  envs=()
  while [[ "${words[0]}" == *=* && "${words[0]}" != */* ]]; do envs+=("${words[0]}"); words=("${words[@]:1}"); done
  name=${words[0]}; kind=${words[1]}; rest=("${words[@]:2}")
  out="$ROOT/runs/$name"
  if [ -f "$out/timing_job.json" ]; then echo "$(date '+%F %T') skip $name (done)"; continue; fi
  state="-"
  if [ "$kind" = stray ] || [ "$kind" = inspect ]; then state=$(idle); fi
  echo "$(date '+%F %T') start $name ($kind ${rest[*]}) env [${envs[*]}] machine $state"
  env "${envs[@]}" bash scripts/with_memory_guard.sh bash scripts/timing/job_eval.sh "$code" "$out" "$kind" "${rest[@]}" \
    > "runs/t1129/logs/$name.log" 2>&1
  echo "$(date '+%F %T') end $name: exit $? $(tail -1 "runs/t1129/logs/$name.log")"
done < "$list"
echo "$(date '+%F %T') queue finished"
