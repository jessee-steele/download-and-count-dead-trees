#!/bin/bash
#SBATCH --job-name=pcnaip_confstats_template
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
# Step 8, template mode: conf_mean / conf_median / conf_std per hectare of a merged map, pooling
# the points of its source state-years. Run on the merged, clipped map before masking (step 14).
# Usage: sbatch --account=... --partition=standard --output=... jobs/confstats_template.sbatch [--template TIF] [args]
set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "Confidence statistics (template) on $(hostname) at $(date): $*"
"$INF_PYTHON" -u "$PIPELINE_DIR/08_confidence_stats.py" --root "$NAIP_ROOT" --template "$@"
