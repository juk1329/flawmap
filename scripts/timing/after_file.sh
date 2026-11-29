#!/usr/bin/env bash
# Waits until <file> contains <text>, then runs the rest (chains queues without matching process names).
#   bash scripts/timing/after_file.sh <file> <text> <command...>
set -u
f=$1; txt=$2; shift 2
until [ -f "$f" ] && grep -q -F -- "$txt" "$f"; do sleep 20; done
exec "$@"
