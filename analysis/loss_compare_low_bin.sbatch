#!/bin/bash
#SBATCH --job-name=loss_low
#SBATCH --account=ecors
#SBATCH --partition=standard
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/logs/analysis/loss_low_%j.out
# One-off analysis (not part of the workflow): see loss_compare_low_bin.py. Args are passed through.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/loss_compare_low_bin.py" "$@"
