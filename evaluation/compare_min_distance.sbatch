#!/bin/bash
#SBATCH --job-name=eval_min_distance
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# CPU only: scores cached heatmaps (no model prediction). See compare_min_distance.py.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1 SM_FRAMEWORK=tf.keras
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/evaluation/compare_min_distance.py" "$@"
