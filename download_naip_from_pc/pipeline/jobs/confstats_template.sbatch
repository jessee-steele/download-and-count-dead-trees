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
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "Confidence statistics (template) on $(hostname) at $(date): $*"
"$INF_PYTHON" -u "$PIPELINE_DIR/08_confidence_stats.py" --root "$NAIP_ROOT" --template "$@"
