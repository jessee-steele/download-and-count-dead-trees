#!/bin/bash
#SBATCH --job-name=pcnaip_state_boundaries
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
# Step 00 (reference data): newest Census state boundaries for the states in targets.csv,
# merged and dissolved (used by step 10 and step 11 as the default boundary).
# Usage: sbatch --account=... --partition=standard --output=... jobs/state_boundaries.sbatch [extra 00_get_state_boundaries.py args]
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "State boundaries on $(hostname) at $(date)"
"$INF_PYTHON" -u "$PIPELINE_DIR/00_get_state_boundaries.py" "$@"
