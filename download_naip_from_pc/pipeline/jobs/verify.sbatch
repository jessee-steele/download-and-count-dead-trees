#!/bin/bash
#SBATCH --job-name=pcnaip_verify
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
# --partition, --account, --output, --mail-*, --dependency are set by submit.sh
# Requires: STATE, YEAR; optional RECHECK=1

set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $MODULES

echo "PC verify ${STATE} ${YEAR} on $(hostname) at $(date)"
"$PYTHON" -u "$PIPELINE_DIR/03_verify_downloads.py" --state "$STATE" --year "$YEAR" \
    --root "$NAIP_ROOT" --scale "$SCALE" ${RECHECK:+--recheck}
