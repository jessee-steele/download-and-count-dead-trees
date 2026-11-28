#!/bin/bash
#SBATCH --job-name=eval_model
#SBATCH --account=ecors
#SBATCH --partition=gpu
#SBATCH --constraint=a100|a40|a6000
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/evaluation/eval_single_model_%j.out
# Predicts the 137 test patches with one saved model and scores them; see eval_single_model.py.
# Usage: sbatch evaluation/eval_single_model.sbatch --model <saved_models folder> [--rescore]
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1 SM_FRAMEWORK=tf.keras
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/evaluation/eval_single_model.py" "$@"
