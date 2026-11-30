#!/bin/bash
#SBATCH --job-name=csq_fetch
#SBATCH --account=ecors
#SBATCH --partition=standard
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/logs/analysis/csq_fetch_%j.out
# One-off analysis (not part of the workflow): see consequences_fetch.py. Args are passed through.
# Uses the Earth Engine environment of download_naip_from_gee.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_gee/pipeline/pipeline_config.sh"
module purge
module load $MODULES
export PYTHONNOUSERSITE=1
"$PYTHON" -u -W ignore::DeprecationWarning "$HOME/download-and-count-dead-trees/analysis/consequences_fetch.py" "$@"
