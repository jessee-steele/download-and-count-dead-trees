#!/bin/bash
#SBATCH --job-name=pcnaip_confstats
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
# --partition, --account, --output, --mail-*, --dependency are set by submit.sh
# Requires: STATE, YEAR

set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "PC confidence statistics ${STATE} ${YEAR} on $(hostname) at $(date)"
# geopandas/shapely/pyproj come from the inference env (read-only use); no GPU needed
"$INF_PYTHON" -u "$PIPELINE_DIR/08_confidence_stats.py" --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT"
