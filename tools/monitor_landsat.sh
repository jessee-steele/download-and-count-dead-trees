#!/bin/bash
# Landsat VI watch: failed tasks, merges finished, running count dropping to 0.
start=${1:-2026-11-17T00:00:00}; minstart=${2:-$start}; seen=""; zero=0   # arg 2: ignore tasks that STARTED before this
while true; do
  n=$(squeue -u rxv7nr -h -t R -o "%j" | grep -c landsatvi)
  # alert only if nothing has run for 3 polls in a row (6 min) while jobs are still queued (not array-to-array gaps)
  if [ "$n" = 0 ]; then zero=$((zero + 1)); else zero=0; fi
  [ "$zero" = 3 ] && [ -n "$(squeue -u rxv7nr -h -o %j | grep landsatvi)" ] && echo "$(date +%H:%M) no landsat task has run for 6 min (still queued)"
  out=$(sacct -u rxv7nr -S "$start" -X -n -P -o JobID,JobName,State,ExitCode,Start 2>/dev/null | grep landsatvi | grep -Ev "RUNNING|PENDING" | awk -F'|' -v m="$minstart" '$5 >= m {print $1"|"$2"|"$3"|"$4}' || true)
  while IFS= read -r l; do
    [ -z "$l" ] && continue
    case "$seen" in *"|$l|"*) continue;; esac
    seen="$seen|$l|"
    case "$l" in
      *merge*COMPLETED*) echo "MERGE DONE: $l";;
      *COMPLETED*) ;;
      *) echo "PROBLEM: $l";;
    esac
  done <<<"$out"
  [ -z "$(squeue -u rxv7nr -h -o %j | grep landsatvi)" ] && { echo "ALL LANDSAT VI JOBS FINISHED"; exit 0; }
  sleep 120
done
