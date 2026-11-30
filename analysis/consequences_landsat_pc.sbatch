#!/bin/bash
#SBATCH --job-name=csq_landsat
#SBATCH --account=ecors
#SBATCH --partition=standard
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/logs/analysis/csq_landsat_%A_%a.out
# One-off: see consequences_landsat_pc.py. Array task = SLURM_ARRAY_TASK_ID of N (pass --n_tasks N).
# Uses the Planetary Computer environment of the PC pipeline (same as step 12).
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $MODULES
export PYTHONNOUSERSITE=1
"$PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/consequences_landsat_pc.py" --task "${SLURM_ARRAY_TASK_ID:-0}" "$@"
