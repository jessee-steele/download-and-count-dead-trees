#!/bin/bash
#SBATCH --job-name=pcnaip_coarse
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
# Step 11: aggregate a 100 m hectare map (default: the clipped merge) to coarse cells (default 1, 5 and 10 km).
# Usage: sbatch --account=... --partition=standard --output=... jobs/aggregate_coarse.sbatch [extra 11_aggregate_coarse.py args]
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "PC coarse aggregation on $(hostname) at $(date)"
"$INF_PYTHON" -u "$PIPELINE_DIR/11_aggregate_coarse.py" --root "$NAIP_ROOT" "$@"
