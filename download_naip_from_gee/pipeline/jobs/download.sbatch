#!/bin/bash
#SBATCH --job-name=naip_download
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
# --array, --partition, --account, --output, --mail-*, --dependency are set by submit.sh
# Requires: STATE, YEAR, CHUNK_SIZE, TASK_MAX_REQUESTS (passed with --export by submit.sh)

set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_gee/pipeline/pipeline_config.sh"
module purge
module load $MODULES

echo "Download ${STATE} ${YEAR} chunk ${SLURM_ARRAY_TASK_ID} (size ${CHUNK_SIZE}, max ${TASK_MAX_REQUESTS} EE requests) on $(hostname) at $(date)"
"$PYTHON" -u "$PIPELINE_DIR/02_download_tiles.py" \
    --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT" \
    --chunk "$SLURM_ARRAY_TASK_ID" --chunk_size "$CHUNK_SIZE" \
    --scale "$SCALE" --resampling "$RESAMPLING" --max_requests "$TASK_MAX_REQUESTS"
