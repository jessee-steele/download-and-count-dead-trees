#!/bin/bash
# NAIP state-year pipeline, steps 1-3. Only sbatch / light queries run on the login node.
#
# Batch (edit targets.csv, then):
#   ./submit.sh run [targets.csv]                 manifest + download + verify every listed state-year
#   ./submit.sh status [targets.csv]              one-line status per state-year
#   ./submit.sh years ST [ST ...]                 which NAIP years exist for these states
# One state-year:
#   ./submit.sh manifest ST YEAR [--overwrite]    step 1: build the tile manifest
#   ./submit.sh download ST YEAR [--chunks SPEC]  step 2: download array (+ step 3 verify afterwards)
#                                                 SPEC limits it to some chunks, e.g. 0 or 0-3,7
#   ./submit.sh verify   ST YEAR [--recheck]      step 3 alone
#
# Only one download array runs at a time (new ones wait for queued ones), so Earth
# Engine load stays at MAX_CONCURRENT tiles. Rerunning "run" or "download" is how you
# retry: validated tiles are skipped, complete or already-queued state-years are left alone.

set -euo pipefail
SELF="$(readlink -f "$0")"
source "$(dirname "$SELF")/pipeline_config.sh"

usage() { sed -n '2,17p' "$SELF"; exit 1; }
[ $# -ge 1 ] || usage
STEP=$1; shift

load_python() {   # for the light commands that run python directly
  type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
  module purge >/dev/null 2>&1; module load $MODULES >/dev/null 2>&1
  [ -x "$PYTHON" ] || { echo "Python env missing: $PYTHON (see pipeline_config.sh)"; exit 1; }
}

COMMON=(--parsable --partition="$PARTITION" --mail-user="$MAIL_USER" --mail-type=END,FAIL)
[ -n "$ACCOUNT" ] && COMMON+=(--account="$ACCOUNT")
TASK_MAX_REQUESTS=$(( EE_MAX_REQUESTS / MAX_CONCURRENT )); [ "$TASK_MAX_REQUESTS" -ge 1 ] || TASK_MAX_REQUESTS=1

check_st_year() {
  [[ $1 =~ ^[A-Z]{2}$ ]] || { echo "State must be a 2-letter code: '$1'"; return 1; }
  [[ $2 =~ ^[0-9]{4}$ ]] || { echo "Year must be 4 digits: '$2'"; return 1; }
}
manifest_of() { echo "$NAIP_ROOT/$1_$2/manifest.csv"; }
logdir_of()   { local d="$LOG_ROOT/$1_$2"; mkdir -p "$d"; echo "$d"; }
n_to_download() {  # rows whose 'download' column is True (column found by header name)
  awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="download") c=i; next} $c=="True"{n++} END{print n+0}' "$1"
}
n_validated() {
  local d="$NAIP_ROOT/$1_$2/tiles"
  [ -d "$d" ] && find "$d" -maxdepth 1 -name '*.tif' ! -name '*.part.tif' | wc -l || echo 0
}
queued_for() { squeue --me -h -o "%j" 2>/dev/null | grep -cE "^naip_(manifest|download|verify)_$1_$2$" || true; }
queued_download_arrays() {  # job ids of our download arrays still queued/running, colon-joined
  squeue --me -h -o "%F %j" 2>/dev/null | awk '$2 ~ /^naip_download_/ {print $1}' | sort -u | paste -sd: -
}

submit_verify() {  # ST YEAR [dependency-job-id]
  local dep=(); [ -n "${3:-}" ] && dep=(--dependency="afterany:$3")
  sbatch "${COMMON[@]}" "${dep[@]}" --job-name="naip_verify_$1_$2" \
    --output="$(logdir_of "$1" "$2")/%x_%j.out" \
    --export=ALL,STATE="$1",YEAR="$2",RECHECK="${RECHECK:-}" \
    "$PIPELINE_DIR/jobs/verify.sbatch"
}

submit_manifest() {  # ST YEAR OVERWRITE [dependency-job-id]
  local dep=(); [ -n "${4:-}" ] && dep=(--dependency="afterany:$4")
  sbatch "${COMMON[@]}" "${dep[@]}" --job-name="naip_manifest_$1_$2" \
    --output="$(logdir_of "$1" "$2")/%x_%j.out" \
    --export=ALL,STATE="$1",YEAR="$2",OVERWRITE="$3" \
    "$PIPELINE_DIR/jobs/manifest.sbatch"
}

# submit_download ST YEAR [ARRAY-SPEC]; prints "array_id verify_id nchunk ntiles array_spec"
submit_download() {
  local st=$1 yr=$2 spec=${3:-} m n nchunk dep=() prev jid vjid maxc
  m=$(manifest_of "$st" "$yr")
  [ -f "$m" ] || { echo "No manifest yet: $m (run: $SELF manifest $st $yr)" >&2; return 1; }
  n=$(n_to_download "$m")
  [ "$n" -gt 0 ] || { echo "$st $yr: manifest has no tiles to download." >&2; return 1; }
  nchunk=$(( (n + CHUNK_SIZE - 1) / CHUNK_SIZE ))
  if [ -n "$spec" ]; then
    [[ $spec =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || { echo "Bad --chunks value: $spec" >&2; return 1; }
    maxc=$(tr ',-' '\n\n' <<<"$spec" | sort -n | tail -1)
    [ "$maxc" -lt "$nchunk" ] || { echo "Chunk $maxc out of range: valid chunks are 0-$((nchunk - 1))" >&2; return 1; }
  else
    spec="0-$((nchunk - 1))"
  fi
  prev=$(queued_download_arrays)
  [ -n "$prev" ] && dep=(--dependency="afterany:$prev")
  jid=$(sbatch "${COMMON[@]}" "${dep[@]}" --job-name="naip_download_${st}_${yr}" \
        --array="$spec%$MAX_CONCURRENT" --output="$(logdir_of "$st" "$yr")/%x_%A_%a.out" \
        --export=ALL,STATE="$st",YEAR="$yr",CHUNK_SIZE="$CHUNK_SIZE",TASK_MAX_REQUESTS="$TASK_MAX_REQUESTS" \
        "$PIPELINE_DIR/jobs/download.sbatch")
  vjid=$(submit_verify "$st" "$yr" "$jid")
  echo "$jid $vjid $nchunk $n $spec ${prev:-none}"
}

read_targets() {  # prints unique "ST YEAR" lines; returns 1 if any line is malformed
  local f=$1 line st yr ln=0 bad=0 out=""
  [ -f "$f" ] || { echo "Targets file not found: $f" >&2; return 1; }
  while IFS= read -r line || [ -n "$line" ]; do
    # Tolerate spreadsheet exports: Windows line endings, quotes, trailing commas.
    ln=$((ln + 1)); line=${line//$'\r'/}; line=${line//\"/}; line=${line%%#*}
    line=$(tr ',' ' ' <<<"$line" | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//')
    [ -z "$line" ] && continue
    read -r st yr _ <<<"$line"; st=${st^^}
    [ "$st" = "STATE" ] && continue
    if check_st_year "$st" "$yr" >&2; then out+="$st $yr"$'\n'; else echo "  ($f line $ln)" >&2; bad=1; fi
  done < "$f"
  printf '%s' "$out" | awk 'NF && !seen[$0]++'
  return $bad
}

case "$STEP" in
  years)
    [ $# -ge 1 ] || usage
    load_python
    "$PYTHON" "$PIPELINE_DIR/00_list_years.py" "$@" 2> >(grep -v Warning >&2)
    ;;

  status)
    load_python
    "$PYTHON" "$PIPELINE_DIR/04_status.py" --root "$NAIP_ROOT" --targets "${1:-$TARGETS_FILE}"
    ;;

  run)
    TFILE=$(readlink -f "${1:-$TARGETS_FILE}"); DOWNLOADS_ONLY=""
    [ "${2:-}" = "--downloads-only" ] && DOWNLOADS_ONLY=1
    TARGETS=$(read_targets "$TFILE") || { echo "Fix the targets file and rerun; nothing submitted."; exit 1; }
    [ -n "$TARGETS" ] || { echo "No state-years listed in $TFILE"; exit 1; }
    NEED_MANIFEST=()
    while read -r st yr; do
      if [ "$(queued_for "$st" "$yr")" -gt 0 ]; then echo "$st $yr: jobs already queued; leaving it alone"; continue; fi
      m=$(manifest_of "$st" "$yr")
      if [ ! -f "$m" ]; then NEED_MANIFEST+=("$st $yr"); continue; fi
      n=$(n_to_download "$m"); v=$(n_validated "$st" "$yr")
      if [ "$v" -ge "$n" ]; then echo "$st $yr: complete ($v/$n tiles)"; continue; fi
      if out=$(submit_download "$st" "$yr"); then
        read -r jid vjid nchunk ntiles spec prev <<<"$out"
        echo "$st $yr: download array $jid ($((n - v)) of $n tiles left, $nchunk chunks), verify $vjid, waits for: $prev"
      else
        echo "$st $yr: download not submitted (see message above)"
      fi
    done <<<"$TARGETS"

    if [ ${#NEED_MANIFEST[@]} -gt 0 ]; then
      if [ -n "$DOWNLOADS_ONLY" ]; then
        printf '%s: still no manifest (did its manifest job fail? see its log); skipped\n' "${NEED_MANIFEST[@]}"
      else
        prev=""
        for t in "${NEED_MANIFEST[@]}"; do
          read -r st yr <<<"$t"
          prev=$(submit_manifest "$st" "$yr" "" "$prev")
          echo "$st $yr: manifest job $prev"
        done
        mkdir -p "$LOG_ROOT"
        did=$(sbatch "${COMMON[@]}" --dependency="afterany:$prev" --job-name="naip_dispatch" \
              --output="$LOG_ROOT/%x_%j.out" --export=ALL,TARGETS="$TFILE" \
              "$PIPELINE_DIR/jobs/dispatch.sbatch")
        echo "Dispatch job $did will submit their downloads after the last manifest finishes."
      fi
    fi
    echo "Check progress: $SELF status $TFILE"
    ;;

  manifest|download|verify)
    [ $# -ge 2 ] || usage
    ST=${1^^}; YR=$2; shift 2
    check_st_year "$ST" "$YR" || exit 1
    [ -x "$PYTHON" ] || { echo "Python env missing: $PYTHON (see pipeline_config.sh)"; exit 1; }
    case "$STEP" in
      manifest)
        OVERWRITE=""; [ "${1:-}" = "--overwrite" ] && OVERWRITE=1
        if [ -f "$(manifest_of "$ST" "$YR")" ] && [ -z "$OVERWRITE" ]; then
          echo "Manifest already exists: $(manifest_of "$ST" "$YR") (pass --overwrite only before any downloads)"; exit 1
        fi
        JID=$(submit_manifest "$ST" "$YR" "$OVERWRITE")
        echo "Submitted manifest job $JID  (log: $(logdir_of "$ST" "$YR")/naip_manifest_${ST}_${YR}_${JID}.out)"
        ;;
      download)
        SPEC=""
        if [ "${1:-}" = "--chunks" ]; then
          SPEC=${2:-}; [ -n "$SPEC" ] || { echo "--chunks needs a value, e.g. --chunks 0 or --chunks 0-3,7"; exit 1; }
        elif [ -n "${1:-}" ]; then
          echo "Unknown option: $1"; usage
        fi
        OUT=$(submit_download "$ST" "$YR" "$SPEC") || exit 1
        read -r JID VJID NCHUNK N ARR PREV <<<"$OUT"
        echo "Submitted download array $JID: chunks $ARR of $NCHUNK ($N tiles, $CHUNK_SIZE per chunk), $MAX_CONCURRENT at a time, $TASK_MAX_REQUESTS EE requests each"
        [ "$PREV" != "none" ] && echo "  waits for queued download array(s): $PREV"
        echo "Submitted verify job $VJID (runs after the array finishes)"
        echo "Logs: $LOG_ROOT/${ST}_${YR}"
        ;;
      verify)
        [ "${1:-}" = "--recheck" ] && RECHECK=1
        VJID=$(submit_verify "$ST" "$YR")
        echo "Submitted verify job $VJID  (log: $LOG_ROOT/${ST}_${YR}/naip_verify_${ST}_${YR}_${VJID}.out)"
        ;;
    esac
    ;;

  *) usage ;;
esac
