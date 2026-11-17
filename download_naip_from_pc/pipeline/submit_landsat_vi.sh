#!/bin/bash
# Submit step 12 (Landsat NIRv/SAVI) for state-years, one array after another so that at most
# THROTTLE tasks run at once overall, each followed by its merge job.
# Usage: ./submit_landsat_vi.sh [THROTTLE] ST_YEAR [ST_YEAR ...]     e.g. ./submit_landsat_vi.sh 32 OR_2012 ID_2023
set -euo pipefail
cd "$(dirname "$0")"
source pipeline_config.sh
THROTTLE=$1; shift
LOGS="$HOME/download-and-count-dead-trees/claude_logs/pc"
prev="${AFTER:-}"   # optional: job id the first array waits for (AFTER=123 ./submit_landsat_vi.sh ...)
for sy in "$@"; do
  st=${sy%_*}; yr=${sy#*_}
  man="$NAIP_ROOT/$sy/manifest.csv"
  n=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="download") c=i} NR>1 && tolower($c)=="true"' "$man" | wc -l)
  nch=$(( (n + CHUNK_SIZE - 1) / CHUNK_SIZE ))
  mkdir -p "$LOGS/$sy"
  dep=(); [ -n "$prev" ] && dep=(--dependency="afterany:$prev")
  aid=$(sbatch --parsable --account="$ACCOUNT" --partition=standard --array="0-$((nch - 1))%$THROTTLE" \
        "${dep[@]}" --job-name="pcnaip_landsatvi_$sy" --output="$LOGS/$sy/%x_%A_%a.out" \
        --export=ALL,STATE="$st",YEAR="$yr",CHUNK_SIZE="$CHUNK_SIZE" jobs/landsat_vi.sbatch)
  mid=$(sbatch --parsable --account="$ACCOUNT" --partition=standard --dependency="afterany:$aid" \
        --job-name="pcnaip_landsatvi_merge_$sy" --output="$LOGS/$sy/%x_%j.out" --mem=32G --time=01:00:00 \
        --export=ALL,STATE="$st",YEAR="$yr",MERGE=1 jobs/landsat_vi.sbatch)
  echo "$sy: $n tiles, $nch chunks -> array $aid, merge $mid"
  prev=$aid
done
