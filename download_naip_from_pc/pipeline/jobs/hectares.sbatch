#!/bin/bash
#SBATCH --job-name=pcnaip_hectares
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
# --partition, --account, --output, --mail-*, --dependency are set by submit.sh
# Requires: STATE, YEAR

set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "PC hectare aggregation ${STATE} ${YEAR} on $(hostname) at $(date)"
# geopandas/shapely/pyproj come from the inference env (read-only use); no GPU needed
"$INF_PYTHON" -u "$PIPELINE_DIR/07_aggregate_hectares.py" --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT"
