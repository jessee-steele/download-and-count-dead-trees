#!/bin/bash
#SBATCH --job-name=pcnaip_redo_download
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
# Step 2 helper: rerun only the download chunks of ST YEAR that still have failed, missing
# tiles (e.g. after a validation fix), skipping tiles already present. Submit it with
# --dependency=afterany:<download array> and add it to the inference array's dependency
# (scontrol update) so inference waits for it; "./submit.sh run" also retries missing
# tiles, but only once nothing for that state-year is queued.
# Usage: sbatch --account=... --partition=standard --output=... jobs/redo_failed_downloads.sbatch ST YEAR
set -euo pipefail
ST=$1; YR=$2
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge; module load $MODULES
D="$NAIP_ROOT/${ST}_${YR}"
CHUNKS=$("$PYTHON" - "$D" <<'PY'
import csv, glob, os, sys
d = sys.argv[1]
out = set()
for f in glob.glob(f"{d}/ledger/chunk_*.csv"):
    for r in csv.DictReader(open(f)):
        if r.get("status") == "failed" and not os.path.exists(f"{d}/tiles/{r['system_index']}.tif"):
            out.add(int(os.path.basename(f)[6:-4]))
print(" ".join(map(str, sorted(out))))
PY
)
echo "$ST $YR: chunks with failed, still-missing tiles: ${CHUNKS:-none}"
for c in $CHUNKS; do
  "$PYTHON" -u "$PIPELINE_DIR/02_download_tiles.py" --state "$ST" --year "$YR" --root "$NAIP_ROOT" \
      --chunk "$c" --chunk_size "$CHUNK_SIZE" --scale "$SCALE" --resampling "$RESAMPLING" \
      --threads "${SLURM_CPUS_PER_TASK:-4}" --connections "$CONNECTIONS" | grep -v " skip (exists)" || true
done
echo "done $(date)"
