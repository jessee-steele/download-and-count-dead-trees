#!/bin/bash
#SBATCH --job-name=pcnaip_mask
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
# Step 14: set cells of a hectare map to no data where a fraction layer (default water_frac) >= a threshold (default 0.75).
# Usage: sbatch --account=... --partition=standard --output=... jobs/apply_mask.sbatch [14_apply_mask.py args]
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "Mask on $(hostname) at $(date): $*"
"$INF_PYTHON" -u "$PIPELINE_DIR/14_apply_mask.py" --root "$NAIP_ROOT" "$@"
