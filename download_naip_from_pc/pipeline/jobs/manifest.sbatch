#!/bin/bash
#SBATCH --job-name=pcnaip_manifest
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
# --partition, --account, --output, --mail-*, --dependency are set by submit.sh
# Requires: STATE, YEAR; optional OVERWRITE=1

set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $MODULES

echo "PC manifest for ${STATE} ${YEAR} (min forest frac ${MIN_FOREST_FRAC}) on $(hostname) at $(date)"
"$PYTHON" -u "$PIPELINE_DIR/01_build_manifest.py" --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT" \
    --min_forest_frac "$MIN_FOREST_FRAC" ${OVERWRITE:+--overwrite}
