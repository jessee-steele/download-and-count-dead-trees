#!/bin/bash
#SBATCH --job-name=mort_vs_nirv
#SBATCH --account=ecors
#SBATCH --partition=standard
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/logs/analysis/mort_vs_nirv_%j.out
# One-off analysis (not part of the workflow): see mortality_vs_nirv.py. Args are passed through.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/mortality_vs_nirv.py" "$@"
