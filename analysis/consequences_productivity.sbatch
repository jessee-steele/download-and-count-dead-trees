#!/bin/bash
#SBATCH --job-name=csq_prod
#SBATCH --account=ecors
#SBATCH --partition=standard
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/logs/analysis/csq_prod_%j.out
# One-off analysis (not part of the workflow): see consequences_productivity.py. Args are passed through.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/consequences_productivity.py" "$@"
