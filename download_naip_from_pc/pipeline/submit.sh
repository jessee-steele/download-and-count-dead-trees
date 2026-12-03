#!/bin/bash
# NAIP state-year pipeline via Microsoft Planetary Computer, steps 1-7.
# Separate from the Earth Engine pipeline; only sbatch / light queries run on the login node.
#
# Batch (edit targets.csv, then):
#   ./submit.sh run [targets.csv]                 everything still needed for each state-year:
#                                                 NLCD mask, manifest, download + verify, then
#                                                 inference -> clip -> hectares (chained)
#   ./submit.sh status [targets.csv]              one-line status per state-year
#   ./submit.sh years ST [ST ...]                 which NAIP years Planetary Computer has (2010+)
# One state / state-year:
#   ./submit.sh nlcd [--landcover [--year YYYY]] ST [ST ...]   one-time NLCD 2008 forest mask (or land-cover
#                                                 classes; --year: Annual NLCD land cover of that year, e.g. 1985)
#                                                 export from Earth Engine
#   ./submit.sh manifest ST YEAR [--overwrite]    step 1: build the tile manifest
#   ./submit.sh download ST YEAR [--chunks SPEC]  step 2: download array (+ step 3 verify; no 5-7)
#                                                 SPEC limits it to some chunks, e.g. 0 or 0-3,7
#   ./submit.sh verify   ST YEAR [--recheck]      step 3 alone
#   ./submit.sh inference ST YEAR [--chunks SPEC] [-- 05_inference.py options]
#                                                 step 5: ensemble tree detection (GPU array)
#   ./submit.sh clip ST YEAR                      step 6: clip points to each tile's quarter-quad cell
#   ./submit.sh hectares ST YEAR                  step 7: dead trees per 100 m cell (EPSG:5070)
#   ./submit.sh confstats ST YEAR                 step 8 (draft, not chained): per-cell confidence
#                                                 statistics, run after step 7 is complete
# Tiles you already have (instead of steps 00-3; see 01b_manifest_from_tiles.py for the requirements):
#   ./submit.sh local ST YEAR DIR [--dates CSV] [--recursive] [--overwrite]
#                                                 step 1b: manifest + links from the GeoTIFFs in DIR,
#                                                 then steps 5 -> 6 -> 7 (chained)
#   ./submit.sh downstream ST YEAR                steps 5 -> 6 -> 7 for what is still needed
# Landsat and multi-state post-processing (see README.md for the order):
#   ./submit.sh landsat [THROTTLE] ST_YEAR [...]  step 12: Landsat NIRv/SAVI per hectare (array + merge
#                                                 per state-year, chained; default THROTTLE 32)
#   ./submit.sh boundaries [args]                 step 00: Census state boundaries for targets.csv
#   ./submit.sh merge [--product landsat_vi] [args]   step 9: merge state maps (newest year per state)
#   ./submit.sh boundary [--input TIF] [args]     step 10: clip a map to the state boundary
#   ./submit.sh coarse [--input TIF] [args]       step 11: aggregate a 100 m map to 1 and 5 km
#   ./submit.sh landcover [--template TIF | --state ST --year YEAR] [args]
#                                                 step 13: water_frac per hectare from NLCD 2008
#                                                 (needs ./submit.sh nlcd --landcover first)
#   ./submit.sh confstats_template [TIF] [args]   step 8 on a merged map: + conf_mean/median/std bands
#                                                 (points of all source state-years pooled per cell)
#   ./submit.sh mask [--input TIF] [--threshold 0.75] [args]
#                                                 step 14: hectares with water_frac >= 0.75 -> no data
#                                                 (args are passed to the python script; --help there)
#
# Only one PC download array and one inference array run at a time (new ones wait for
# queued ones), so at most MAX_CONCURRENT download tasks and INF_MAX_CONCURRENT GPUs are
# in use. Rerunning "run" is how you retry: finished work is skipped, complete or
# already-queued state-years are left alone, and only unfinished inference chunks rerun.

set -euo pipefail
SELF="$(readlink -f "$0")"
source "$(dirname "$SELF")/pipeline_config.sh"
P=$JOB_PREFIX
[ -n "$ACCOUNT" ] || { echo "ACCOUNT is not set: copy pipeline_config.local.example.sh to pipeline_config.local.sh and set your allocation"; exit 1; }

usage() { sed -n '2,49p' "$SELF"; exit 1; }
[ $# -ge 1 ] || usage
STEP=$1; shift

load_python() {   # for the light commands that run python directly
  type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
  module purge >/dev/null 2>&1; module load $MODULES >/dev/null 2>&1
  [ -x "$PYTHON" ] || { echo "Python env missing: $PYTHON (see pipeline_config.sh)"; exit 1; }
}

COMMON=(--parsable --partition="$PARTITION" --mail-user="$MAIL_USER" --mail-type=END,FAIL)
[ -n "$ACCOUNT" ] && COMMON+=(--account="$ACCOUNT")

check_st_year() {
  [[ $1 =~ ^[A-Z]{2}$ ]] || { echo "State must be a 2-letter code: '$1'"; return 1; }
  [[ $2 =~ ^[0-9]{4}$ ]] || { echo "Year must be 4 digits: '$2'"; return 1; }
}
manifest_of() { echo "$NAIP_ROOT/$1_$2/manifest.csv"; }
mask_of()     { echo "$NAIP_ROOT/_reference/nlcd2008_forest/$1.tif"; }
logdir_of()   { local d="$LOG_ROOT/$1"; mkdir -p "$d"; echo "$d"; }
n_to_download() {  # rows whose 'download' column is True (column found by header name)
  awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="download") c=i; next} $c=="True"{n++} END{print n+0}' "$1"
}
n_validated() {
  local d="$NAIP_ROOT/$1_$2/tiles"
  [ -d "$d" ] && find "$d" -maxdepth 1 -name '*.tif' ! -name '*.part.tif' | wc -l || echo 0
}
queued_for() { squeue --me -h -o "%j" 2>/dev/null | grep -cE "^${P}_(manifest|download|verify|inference|clip|hectares)_$1_$2$" || true; }
queued_arrays() {  # job ids of this pipeline's <step> arrays still queued/running, colon-separated
  squeue --me -h -o "%F %j" 2>/dev/null | awk -v p="^${P}_$1_" '$2 ~ p {print $1}' | sort -u | paste -sd: -
}
queued_download_arrays() { queued_arrays download; }
work_needed() {  # ST YEAR -> "<inference chunk spec or -> <need_clip> <need_hectares>"
  ( load_python; "$PYTHON" "$PIPELINE_DIR/04_status.py" --root "$NAIP_ROOT" --work "$1" "$2" --chunk_size "$CHUNK_SIZE" )
}

submit_nlcd() {  # "ST ST ..." [product] [nlcd year] -> job id
  sbatch "${COMMON[@]}" --job-name="${P}_nlcd" --output="$(logdir_of _reference)/%x_%j.out" \
    --export=ALL,STATES="$1",PRODUCT="${2:-forest}",NLCD_YEAR="${3:-2008}" "$PIPELINE_DIR/jobs/nlcd.sbatch"
}

submit_verify() {  # ST YEAR [dependency-job-id]
  local dep=(); [ -n "${3:-}" ] && dep=(--dependency="afterany:$3")
  sbatch "${COMMON[@]}" "${dep[@]}" --job-name="${P}_verify_$1_$2" \
    --output="$(logdir_of "$1_$2")/%x_%j.out" \
    --export=ALL,STATE="$1",YEAR="$2",RECHECK="${RECHECK:-}" \
    "$PIPELINE_DIR/jobs/verify.sbatch"
}

submit_manifest() {  # ST YEAR OVERWRITE [dependency]   (dependency like afterok:123 or afterany:123)
  local dep=(); [ -n "${4:-}" ] && dep=(--dependency="$4")
  sbatch "${COMMON[@]}" "${dep[@]}" --job-name="${P}_manifest_$1_$2" \
    --output="$(logdir_of "$1_$2")/%x_%j.out" \
    --export=ALL,STATE="$1",YEAR="$2",OVERWRITE="$3",MIN_FOREST_FRAC="$MIN_FOREST_FRAC" \
    "$PIPELINE_DIR/jobs/manifest.sbatch"
}

# submit_download ST YEAR [ARRAY-SPEC]; prints "array_id verify_id nchunk ntiles array_spec prev"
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
  jid=$(sbatch "${COMMON[@]}" "${dep[@]}" --job-name="${P}_download_${st}_${yr}" \
        --cpus-per-task="$TASK_CPUS" \
        --array="$spec%$MAX_CONCURRENT" --output="$(logdir_of "${st}_${yr}")/%x_%A_%a.out" \
        --export=ALL,STATE="$st",YEAR="$yr",CHUNK_SIZE="$CHUNK_SIZE",CONNECTIONS="$CONNECTIONS" \
        "$PIPELINE_DIR/jobs/download.sbatch")
  vjid=$(submit_verify "$st" "$yr" "$jid")
  echo "$jid $vjid $nchunk $n $spec ${prev:-none}"
}

# submit_downstream ST YEAR [DEP_JOB]: steps 5 -> 6 -> 7 for what is still needed.
# Inference waits for DEP_JOB (the state-year's download array) and for queued inference
# arrays of other state-years (one GPU array at a time); clip runs after inference
# whatever its exit status; hectares only if clip succeeds. Prints a one-line summary.
submit_downstream() {
  local st=$1 yr=$2 dep_job=${3:-} spec need_clip need_hect deps=() prev ijid="" cjid="" hjid="" msg=()
  read -r spec need_clip need_hect <<<"$(work_needed "$st" "$yr")"
  [ -n "${need_hect:-}" ] || { echo "could not determine steps 5-7 work for $st $yr (status helper failed)"; return 1; }
  [ "$need_hect" = 0 ] && { echo "nothing to do (inference, clip and hectares complete)"; return 0; }
  local logd; logd=$(logdir_of "${st}_${yr}")
  if [ "$spec" != "-" ]; then
    prev=$(queued_arrays inference)
    deps=(); local d="${dep_job:+afterany:$dep_job}"
    [ -n "$prev" ] && d="${d:+$d,}afterany:$prev"
    [ -n "$d" ] && deps=(--dependency="$d")
    ijid=$(sbatch --parsable --partition="$INF_PARTITION" --constraint="$INF_CONSTRAINT" \
           --account="$ACCOUNT" --mail-user="$MAIL_USER" --mail-type=FAIL "${deps[@]}" \
           --job-name="${P}_inference_${st}_${yr}" --array="$spec%$INF_MAX_CONCURRENT" \
           --output="$logd/%x_%A_%a.out" \
           --export=ALL,STATE="$st",YEAR="$yr",CHUNK_SIZE="$CHUNK_SIZE",INF_ARGS="" \
           "$PIPELINE_DIR/jobs/inference.sbatch")
    msg+=("inference $ijid (chunks $spec)")
    dep_job=$ijid
  fi
  deps=(); [ -n "$dep_job" ] && deps=(--dependency="afterany:$dep_job")
  if [ "$need_clip" = 1 ]; then
    cjid=$(sbatch "${COMMON[@]}" "${deps[@]}" --job-name="${P}_clip_${st}_${yr}" \
           --output="$logd/%x_%j.out" --export=ALL,STATE="$st",YEAR="$yr" "$PIPELINE_DIR/jobs/clip_points.sbatch")
    msg+=("clip $cjid")
    deps=(--dependency="afterok:$cjid" --kill-on-invalid-dep=yes)
  fi
  hjid=$(sbatch "${COMMON[@]}" "${deps[@]}" --job-name="${P}_hectares_${st}_${yr}" \
         --output="$logd/%x_%j.out" --export=ALL,STATE="$st",YEAR="$yr" "$PIPELINE_DIR/jobs/hectares.sbatch")
  msg+=("hectares $hjid")
  local line="" x
  for x in "${msg[@]}"; do line+="${line:+ -> }$x"; done
  echo "$line"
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
    "$PYTHON" "$PIPELINE_DIR/00_list_years.py" "$@"
    ;;

  status)
    load_python
    "$PYTHON" "$PIPELINE_DIR/04_status.py" --root "$NAIP_ROOT" --targets "${1:-$TARGETS_FILE}"
    ;;

  nlcd)
    PRODUCT=forest
    [ "${1:-}" = "--landcover" ] && { PRODUCT=landcover; shift; }
    NLCD_YEAR=2008
    [ "${1:-}" = "--year" ] && { [ "$PRODUCT" = landcover ] || usage; NLCD_YEAR=$2; shift 2; }
    [ $# -ge 1 ] || usage
    STATES=$(tr 'a-z' 'A-Z' <<<"$*")
    [ -x "$EE_PYTHON" ] || { echo "EE env missing: $EE_PYTHON"; exit 1; }
    JID=$(submit_nlcd "$STATES" "$PRODUCT" "$NLCD_YEAR")
    echo "Submitted NLCD $NLCD_YEAR $PRODUCT export $JID for: $STATES  (log: $LOG_ROOT/_reference/${P}_nlcd_${JID}.out)"
    ;;

  run)
    TFILE=$(readlink -f "${1:-$TARGETS_FILE}"); DOWNLOADS_ONLY=""
    [ "${2:-}" = "--downloads-only" ] && DOWNLOADS_ONLY=1
    [ -x "$PYTHON" ] || { echo "Python env missing: $PYTHON (see pipeline_config.sh)"; exit 1; }
    TARGETS=$(read_targets "$TFILE") || { echo "Fix the targets file and rerun; nothing submitted."; exit 1; }
    [ -n "$TARGETS" ] || { echo "No state-years listed in $TFILE"; exit 1; }
    NEED_MANIFEST=()
    while read -r st yr; do
      if [ "$yr" -lt 2010 ]; then echo "$st $yr: not on Planetary Computer (NAIP starts 2010); skipped"; continue; fi
      if [ "$(queued_for "$st" "$yr")" -gt 0 ]; then echo "$st $yr: jobs already queued; leaving it alone"; continue; fi
      m=$(manifest_of "$st" "$yr")
      if [ ! -f "$m" ]; then NEED_MANIFEST+=("$st $yr"); continue; fi
      n=$(n_to_download "$m"); v=$(n_validated "$st" "$yr")
      if [ "$v" -ge "$n" ]; then
        echo "$st $yr: all $n tiles downloaded; steps 5-7: $(submit_downstream "$st" "$yr")"
        continue
      fi
      if out=$(submit_download "$st" "$yr"); then
        read -r jid vjid nchunk ntiles spec prev <<<"$out"
        echo "$st $yr: download array $jid ($((n - v)) of $n tiles left, $nchunk chunks), verify $vjid, waits for: $prev"
        echo "$st $yr:   then $(submit_downstream "$st" "$yr" "$jid")"
      else
        echo "$st $yr: download not submitted (see message above)"
      fi
    done <<<"$TARGETS"

    if [ ${#NEED_MANIFEST[@]} -gt 0 ]; then
      if [ -n "$DOWNLOADS_ONLY" ]; then
        printf '%s: still no manifest (did its manifest job fail? see its log); skipped\n' "${NEED_MANIFEST[@]}"
      else
        # NLCD masks needed by these manifests, exported once in a single job
        missing=$(for t in "${NEED_MANIFEST[@]}"; do read -r st _ <<<"$t"; [ -f "$(mask_of "$st")" ] || echo "$st"; done | sort -u | xargs)
        dep=""
        if [ -n "$missing" ]; then
          njid=$(submit_nlcd "$missing"); dep="afterok:$njid"
          echo "NLCD 2008 mask export job $njid for: $missing (manifests wait for it)"
        fi
        prev=""
        for t in "${NEED_MANIFEST[@]}"; do
          read -r st yr <<<"$t"
          d=$dep; [ -n "$prev" ] && d="${d:+$d,}afterany:$prev"
          prev=$(submit_manifest "$st" "$yr" "" "$d")
          echo "$st $yr: manifest job $prev"
        done
        did=$(sbatch "${COMMON[@]}" --dependency="afterany:$prev" --job-name="${P}_dispatch" \
              --output="$(logdir_of _dispatch)/%x_%j.out" --export=ALL,TARGETS="$TFILE" \
              "$PIPELINE_DIR/jobs/dispatch.sbatch")
        echo "Dispatch job $did will submit their downloads after the last manifest finishes."
      fi
    fi
    echo "Check progress: $SELF status $TFILE"
    ;;

  local)
    [ $# -ge 3 ] || usage
    ST=${1^^}; YR=$2; DIR=$(readlink -f "$3"); shift 3
    check_st_year "$ST" "$YR" || exit 1
    [ -d "$DIR" ] || { echo "Not a folder: $3"; exit 1; }
    [ -x "$PYTHON" ] || { echo "Python env missing: $PYTHON (see envs/README.md)"; exit 1; }
    [ -x "$INF_PYTHON" ] || { echo "Inference env missing: $INF_PYTHON (see envs/README.md)"; exit 1; }
    if [ -f "$(manifest_of "$ST" "$YR")" ] && [[ " $* " != *" --overwrite "* ]]; then
      echo "Manifest already exists: $(manifest_of "$ST" "$YR")"
      echo "  run the remaining steps with:  $SELF downstream $ST $YR   (or pass --overwrite to rebuild it)"; exit 1
    fi
    JID=$(sbatch "${COMMON[@]}" --job-name="${P}_manifest_local_${ST}_${YR}" \
          --output="$(logdir_of "${ST}_${YR}")/%x_%j.out" \
          --export=ALL,STATE="$ST",YEAR="$YR",TILES_DIR="$DIR",LOCAL_ARGS="$*" "$PIPELINE_DIR/jobs/manifest_local.sbatch")
    echo "Submitted local-tile manifest job $JID for $ST $YR from $DIR; it submits steps 5 -> 6 -> 7 when done."
    echo "Log: $LOG_ROOT/${ST}_${YR}/${P}_manifest_local_${ST}_${YR}_${JID}.out   Progress: $SELF status"
    ;;

  downstream)
    [ $# -ge 2 ] || usage
    ST=${1^^}; YR=$2
    check_st_year "$ST" "$YR" || exit 1
    [ -f "$(manifest_of "$ST" "$YR")" ] || { echo "No manifest: $(manifest_of "$ST" "$YR")"; exit 1; }
    [ -x "$INF_PYTHON" ] || { echo "Inference env missing: $INF_PYTHON"; exit 1; }
    echo "$ST $YR: $(submit_downstream "$ST" "$YR")"
    ;;

  inference)
    [ $# -ge 2 ] || usage
    ST=${1^^}; YR=$2; shift 2
    check_st_year "$ST" "$YR" || exit 1
    [ -x "$INF_PYTHON" ] || { echo "Inference env missing: $INF_PYTHON"; exit 1; }
    m=$(manifest_of "$ST" "$YR"); [ -f "$m" ] || { echo "No manifest: $m"; exit 1; }
    n=$(n_to_download "$m"); NCHUNK=$(( (n + CHUNK_SIZE - 1) / CHUNK_SIZE ))
    SPEC="0-$((NCHUNK - 1))"
    if [ "${1:-}" = "--chunks" ]; then SPEC=${2:?--chunks needs a value}; shift 2; fi
    [ "${1:-}" = "--" ] && shift
    JID=$(sbatch --parsable --partition="$INF_PARTITION" --constraint="$INF_CONSTRAINT" \
          --account="$ACCOUNT" --mail-user="$MAIL_USER" --mail-type=END,FAIL \
          --job-name="${P}_inference_${ST}_${YR}" --array="$SPEC%$INF_MAX_CONCURRENT" \
          --output="$(logdir_of "${ST}_${YR}")/%x_%A_%a.out" \
          --export=ALL,STATE="$ST",YEAR="$YR",CHUNK_SIZE="$CHUNK_SIZE",INF_ARGS="$*" \
          "$PIPELINE_DIR/jobs/inference.sbatch")
    echo "Submitted PC inference array $JID: chunks $SPEC of $NCHUNK, $INF_MAX_CONCURRENT GPUs at a time${*:+, options: $*}"
    echo "Logs: $LOG_ROOT/${ST}_${YR}; points: $NAIP_ROOT/${ST}_${YR}/inference/points/"
    ;;

  clip|hectares|confstats)
    [ $# -ge 2 ] || usage
    ST=${1^^}; YR=$2
    check_st_year "$ST" "$YR" || exit 1
    JID=$(sbatch "${COMMON[@]}" --job-name="${P}_${STEP}_${ST}_${YR}" \
          --output="$(logdir_of "${ST}_${YR}")/%x_%j.out" \
          --export=ALL,STATE="$ST",YEAR="$YR" "$PIPELINE_DIR/jobs/${STEP}.sbatch")
    echo "Submitted $STEP job $JID (log: $LOG_ROOT/${ST}_${YR}/${P}_${STEP}_${ST}_${YR}_${JID}.out)"
    ;;

  manifest|download|verify)
    [ $# -ge 2 ] || usage
    ST=${1^^}; YR=$2; shift 2
    check_st_year "$ST" "$YR" || exit 1
    [ -x "$PYTHON" ] || { echo "Python env missing: $PYTHON (see pipeline_config.sh)"; exit 1; }
    case "$STEP" in
      manifest)
        [ "$YR" -ge 2010 ] || { echo "$ST $YR: not on Planetary Computer (NAIP starts 2010)"; exit 1; }
        [ -f "$(mask_of "$ST")" ] || { echo "No NLCD 2008 mask for $ST yet: run  $SELF nlcd $ST"; exit 1; }
        OVERWRITE=""; [ "${1:-}" = "--overwrite" ] && OVERWRITE=1
        if [ -f "$(manifest_of "$ST" "$YR")" ] && [ -z "$OVERWRITE" ]; then
          echo "Manifest already exists: $(manifest_of "$ST" "$YR") (pass --overwrite only before any downloads)"; exit 1
        fi
        JID=$(submit_manifest "$ST" "$YR" "$OVERWRITE")
        echo "Submitted manifest job $JID  (min forest frac $MIN_FOREST_FRAC; log: $LOG_ROOT/${ST}_${YR}/${P}_manifest_${ST}_${YR}_${JID}.out)"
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
        echo "Submitted PC download array $JID: chunks $ARR of $NCHUNK ($N tiles, $CHUNK_SIZE per chunk), $MAX_CONCURRENT at a time"
        [ "$PREV" != "none" ] && echo "  waits for queued PC download array(s): $PREV"
        echo "Submitted verify job $VJID (runs after the array finishes)"
        echo "Logs: $LOG_ROOT/${ST}_${YR}"
        ;;
      verify)
        [ "${1:-}" = "--recheck" ] && RECHECK=1
        VJID=$(submit_verify "$ST" "$YR")
        echo "Submitted verify job $VJID  (log: $LOG_ROOT/${ST}_${YR}/${P}_verify_${ST}_${YR}_${VJID}.out)"
        ;;
    esac
    ;;

  landsat)
    TH=32
    [[ ${1:-} =~ ^[0-9]+$ ]] && { TH=$1; shift; }
    [ $# -ge 1 ] || usage
    exec "$(dirname "$SELF")/submit_landsat_vi.sh" "$TH" "$@"
    ;;

  boundaries|merge|boundary|coarse|landcover|mask|confstats_template)
    case $STEP in
      boundaries) JOB=state_boundaries.sbatch; LD="$LOG_ROOT/_reference" ;;
      merge)      JOB=merge.sbatch;            LD="$LOG_ROOT/_merged" ;;
      boundary)   JOB=clip_boundary.sbatch;    LD="$LOG_ROOT/_merged" ;;
      coarse)     JOB=aggregate_coarse.sbatch; LD="$LOG_ROOT/_merged" ;;
      landcover)  JOB=landcover_fraction.sbatch; LD="$LOG_ROOT/_merged" ;;
      mask)       JOB=apply_mask.sbatch;       LD="$LOG_ROOT/_merged" ;;
      confstats_template) JOB=confstats_template.sbatch; LD="$LOG_ROOT/_merged" ;;
    esac
    mkdir -p "$LD"
    JID=$(sbatch "${COMMON[@]}" --output="$LD/%x_%j.out" "$PIPELINE_DIR/jobs/$JOB" "$@")
    echo "Submitted $STEP job $JID ($JOB $*); log: $LD/"
    ;;

  *) usage ;;
esac
