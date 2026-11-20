#!/bin/bash
#SBATCH --job-name=pcnaip_diagphase
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
# Resampling-phase diagnostic (test 2): ensemble on re-resampled AZ tiles in AZ_2023/test_resample_phase.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1 SM_FRAMEWORK=tf.keras
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/diag_phase.py" "$@"
