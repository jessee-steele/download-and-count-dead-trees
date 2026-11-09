#!/bin/bash
# Submit pipeline steps 1-3 for one state-year. Runs only sbatch on the login node.
#
#   ./submit.sh manifest ST YEAR [--overwrite]   step 1: build the tile manifest
#   ./submit.sh download ST YEAR [--chunks SPEC] step 2: download array (+ step 3 verify afterwards)
#                                                SPEC limits it to some chunks, e.g. 0 or 0-3,7
#   ./submit.sh verify   ST YEAR [--recheck]     step 3 alone
#
# Rerunning "download" is how you retry: tiles already validated are skipped.

set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/pipeline_config.sh"

usage() { sed -n '2,10p' "$0"; exit 1; }
[ $# -ge 3 ] || usage
STEP=$1; STATE=${2^^}; YEAR=$3; shift 3
[[ $STATE =~ ^[A-Z]{2}$ ]] || { echo "State must be a 2-letter code"; exit 1; }
[[ $YEAR =~ ^[0-9]{4}$ ]] || { echo "Year must be 4 digits"; exit 1; }

[ -x "$PYTHON" ] || { echo "Python env missing: $PYTHON (see pipeline_config.sh)"; exit 1; }
mkdir -p "$LOG_DIR"
MANIFEST="$NAIP_ROOT/${STATE}_${YEAR}/manifest.csv"

COMMON=(--parsable --partition="$PARTITION" --mail-user="$MAIL_USER" --mail-type=END,FAIL)
[ -n "$ACCOUNT" ] && COMMON+=(--account="$ACCOUNT")
TAG="${STATE}_${YEAR}"

submit_verify() {  # $1 = optional dependency job id
  local dep=()
  [ -n "${1:-}" ] && dep=(--dependency="afterany:$1")
  sbatch "${COMMON[@]}" "${dep[@]}" --job-name="naip_verify_$TAG" \
    --output="$LOG_DIR/%x_%j.out" \
    --export=ALL,STATE="$STATE",YEAR="$YEAR",RECHECK="${RECHECK:-}" \
    "$PIPELINE_DIR/jobs/verify.sbatch"
}

case "$STEP" in
  manifest)
    OVERWRITE=""; [ "${1:-}" = "--overwrite" ] && OVERWRITE=1
    if [ -f "$MANIFEST" ] && [ -z "$OVERWRITE" ]; then
      echo "Manifest already exists: $MANIFEST (pass --overwrite only before any downloads)"; exit 1
    fi
    JID=$(sbatch "${COMMON[@]}" --job-name="naip_manifest_$TAG" --output="$LOG_DIR/%x_%j.out" \
          --export=ALL,STATE="$STATE",YEAR="$YEAR",OVERWRITE="$OVERWRITE" \
          "$PIPELINE_DIR/jobs/manifest.sbatch")
    echo "Submitted manifest job $JID  (log: $LOG_DIR/naip_manifest_${TAG}_${JID}.out)"
    ;;

  download)
    [ -f "$MANIFEST" ] || { echo "No manifest yet: $MANIFEST (run: $0 manifest $STATE $YEAR)"; exit 1; }
    # Count rows whose 'download' column is True (column located by header name).
    N=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="download") c=i; next} $c=="True"{n++} END{print n+0}' "$MANIFEST")
    [ "$N" -gt 0 ] || { echo "Manifest has no tiles to download."; exit 1; }
    NCHUNK=$(( (N + CHUNK_SIZE - 1) / CHUNK_SIZE ))
    ARRAY="0-$((NCHUNK - 1))"
    if [ "${1:-}" = "--chunks" ]; then
      # Subset of chunks, in SLURM array syntax: 0 | 0-3 | 0,5,9-12
      ARRAY=${2:?"--chunks needs a value, e.g. --chunks 0 or --chunks 0-3,7"}
      [[ $ARRAY =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || { echo "Bad --chunks value: $ARRAY"; exit 1; }
      MAXC=$(tr ',-' '\n\n' <<<"$ARRAY" | sort -n | tail -1)
      [ "$MAXC" -lt "$NCHUNK" ] || { echo "Chunk $MAXC out of range: valid chunks are 0-$((NCHUNK - 1))"; exit 1; }
    elif [ -n "${1:-}" ]; then
      echo "Unknown option: $1"; usage
    fi
    JID=$(sbatch "${COMMON[@]}" --job-name="naip_download_$TAG" \
          --array="$ARRAY%$MAX_CONCURRENT" --output="$LOG_DIR/%x_%A_%a.out" \
          --export=ALL,STATE="$STATE",YEAR="$YEAR",CHUNK_SIZE="$CHUNK_SIZE" \
          "$PIPELINE_DIR/jobs/download.sbatch")
    VJID=$(submit_verify "$JID")
    echo "Submitted download array $JID: chunks $ARRAY of $NCHUNK ($N tiles, $CHUNK_SIZE per chunk), $MAX_CONCURRENT at a time"
    echo "Submitted verify job $VJID (runs after the array finishes)"
    echo "Logs: $LOG_DIR"
    ;;

  verify)
    [ "${1:-}" = "--recheck" ] && RECHECK=1
    VJID=$(submit_verify "")
    echo "Submitted verify job $VJID  (log: $LOG_DIR/naip_verify_${TAG}_${VJID}.out)"
    ;;

  *) usage ;;
esac
