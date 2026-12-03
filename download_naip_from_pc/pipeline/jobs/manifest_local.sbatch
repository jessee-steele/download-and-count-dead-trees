#!/bin/bash
#SBATCH --job-name=pcnaip_manifest_local
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
# --partition, --account, --output, --mail-* are set by submit.sh ("./submit.sh local ST YEAR DIR")
# Requires: STATE, YEAR, TILES_DIR; optional LOCAL_ARGS (extra 01b_manifest_from_tiles.py options)
# Step 1b: manifest + links from tiles already on disk, then submits steps 5 -> 6 -> 7.

set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $MODULES
export PYTHONNOUSERSITE=1

echo "PC manifest from local tiles ${STATE} ${YEAR}: ${TILES_DIR} on $(hostname) at $(date)"
"$PYTHON" -u "$PIPELINE_DIR/01b_manifest_from_tiles.py" --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT" \
  --tiles_dir "$TILES_DIR" ${LOCAL_ARGS:-}
echo "Submitting steps 5 -> 6 -> 7"
"$PIPELINE_DIR/submit.sh" downstream "$STATE" "$YEAR"
