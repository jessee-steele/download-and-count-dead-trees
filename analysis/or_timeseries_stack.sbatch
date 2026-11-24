#!/bin/bash
#SBATCH --job-name=or_timeseries
#SBATCH --account=ecors
#SBATCH --partition=standard
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/logs/analysis/or_timeseries_%j.out
# One-off analysis (not part of the workflow): see or_timeseries_stack.py. Args are passed through.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/or_timeseries_stack.py" "$@"
