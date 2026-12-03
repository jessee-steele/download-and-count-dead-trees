#!/bin/bash
#SBATCH --job-name=pcnaip_landsatvi
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# Step 12: Landsat NIRv/SAVI per hectare matched to the NAIP tiles (12_landsat_vi.py).
# Array mode (one task per download chunk):
#   sbatch --array=0-<n_chunks-1>%32 --export=ALL,STATE=OR,YEAR=2012 --account=... --partition=standard jobs/landsat_vi.sbatch
# Merge mode (after the array; one job):
#   sbatch --export=ALL,STATE=OR,YEAR=2012,MERGE=1 --dependency=afterany:<array> ... jobs/landsat_vi.sbatch
set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $MODULES
export PYTHONNOUSERSITE=1
if [ "${MERGE:-0}" = 1 ]; then
  echo "Landsat VI merge ${STATE} ${YEAR} on $(hostname) at $(date)"
  "$PYTHON" -u "$PIPELINE_DIR/12_landsat_vi.py" --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT" --merge
else
  echo "Landsat VI ${STATE} ${YEAR} chunk ${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date)"
  "$PYTHON" -u "$PIPELINE_DIR/12_landsat_vi.py" --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT" \
      --chunk "$SLURM_ARRAY_TASK_ID" --chunk_size "$CHUNK_SIZE" --threads 4
fi
