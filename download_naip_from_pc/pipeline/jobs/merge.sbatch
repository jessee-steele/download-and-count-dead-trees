#!/bin/bash
#SBATCH --job-name=pcnaip_merge
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
# Step 9: merge per-state maps (dead-tree hectares, or Landsat VI with --product landsat_vi; newest year per state) into one map.
# Usage: sbatch --account=... --partition=standard --output=... jobs/merge.sbatch [extra 09_merge_states.py args]
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "PC hectare merge on $(hostname) at $(date)"
"$INF_PYTHON" -u "$PIPELINE_DIR/09_merge_states.py" --root "$NAIP_ROOT" "$@"
