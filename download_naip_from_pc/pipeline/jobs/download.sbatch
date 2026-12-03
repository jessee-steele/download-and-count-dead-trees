#!/bin/bash
#SBATCH --job-name=pcnaip_download
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
# --array, --partition, --account, --output, --mail-*, --dependency are set by submit.sh
# Requires: STATE, YEAR, CHUNK_SIZE (passed with --export by submit.sh)

set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $MODULES

echo "PC download ${STATE} ${YEAR} chunk ${SLURM_ARRAY_TASK_ID} (size ${CHUNK_SIZE}) on $(hostname) at $(date)"
"$PYTHON" -u "$PIPELINE_DIR/02_download_tiles.py" \
    --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT" \
    --chunk "$SLURM_ARRAY_TASK_ID" --chunk_size "$CHUNK_SIZE" \
    --scale "$SCALE" --resampling "$RESAMPLING" --threads "${SLURM_CPUS_PER_TASK:-$TASK_CPUS}" \
    --connections "$CONNECTIONS"
