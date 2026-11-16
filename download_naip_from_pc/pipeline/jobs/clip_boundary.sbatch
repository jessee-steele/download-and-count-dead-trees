#!/bin/bash
#SBATCH --job-name=pcnaip_clipboundary
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
# Step 10: clip a hectare map (default: the step-9 merge) to the dissolved target-state boundary.
# Usage: sbatch --account=... --partition=standard --output=... jobs/clip_boundary.sbatch [extra 10_clip_to_boundary.py args]
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "PC boundary clip on $(hostname) at $(date)"
"$INF_PYTHON" -u "$PIPELINE_DIR/10_clip_to_boundary.py" --root "$NAIP_ROOT" "$@"
