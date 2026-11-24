#!/bin/bash
#SBATCH --job-name=or_stable_traj
#SBATCH --account=ecors
#SBATCH --partition=standard
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/logs/analysis/or_stable_traj_%j.out
# One-off analysis (not part of the workflow): see or_stable_nirv_trajectory.py. Args are passed through.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/or_stable_nirv_trajectory.py" "$@"
