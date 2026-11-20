#!/bin/bash
#SBATCH --job-name=pcnaip_diaginfer
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
# Edge/position diagnostic: rerun the ensemble on a few tiles with shifted window grids and
# flipped images (in memory only; nothing written to the pipeline folders).
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1 SM_FRAMEWORK=tf.keras
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/diag_infer.py" "$@"
