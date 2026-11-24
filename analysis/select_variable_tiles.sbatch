#!/bin/bash
#SBATCH --job-name=variable_tiles
#SBATCH --account=ecors
#SBATCH --partition=standard
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/logs/analysis/variable_tiles_%j.out
# One-off analysis (not part of the workflow): see select_variable_tiles.py. Args are passed through.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/select_variable_tiles.py" "$@"
