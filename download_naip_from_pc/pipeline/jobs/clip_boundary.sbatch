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
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "PC boundary clip on $(hostname) at $(date)"
"$INF_PYTHON" -u "$PIPELINE_DIR/10_clip_to_boundary.py" --root "$NAIP_ROOT" "$@"
