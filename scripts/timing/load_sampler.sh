#!/usr/bin/env bash
# Every N seconds, one CSV row about the machine and one job's process session, so processing
# times can be read together with the load they ran under (other users' jobs share the CPU/GPU).
#   bash scripts/timing/load_sampler.sh <out.csv> <session id> [seconds=5]
# Columns: epoch, load average (1 min), CPU % and RSS (MB) of the session's processes, GPU
# utilisation %, GPU memory used in total (MB), GPU memory of the session's processes (MB).
# Stops when the session's leader (the job script, whose pid is the session id) has exited. The first
# version waited for the session to empty, but the sampler is in that session itself and never
# stopped (2026-11-26); summarize.py keeps only the samples inside each job's own time window.
set -u
out=$1; sid=$2; dt=${3:-5}
echo "epoch,load1,job_cpu_pct,job_rss_mb,gpu_util_pct,gpu_mem_mb,job_gpu_mem_mb" > "$out"
while kill -0 "$sid" 2>/dev/null; do
  pids=$(ps -s "$sid" -o pid= 2>/dev/null | tr -s ' \n' ' ')
  read -r cpu rss < <(ps -s "$sid" -o pcpu=,rss= 2>/dev/null | awk '{c+=$1; r+=$2} END {printf "%.0f %.0f\n", c, r/1024}')
  read -r load1 _ < /proc/loadavg
  g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  jg=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
       | awk -v P=" $pids " -F', *' '{ if (index(P, " " $1 " ")) s += $2 } END {print s+0}')
  echo "$(date +%s),$load1,$cpu,$rss,${g:-,},$jg" >> "$out"
  sleep "$dt"
done
