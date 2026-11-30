#!/bin/bash
#SBATCH --job-name=mtbs_export
#SBATCH --account=ecors
#SBATCH --partition=standard
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/home/rxv7nr/download-and-count-dead-trees/logs/analysis/mtbs_export_%j.out
# One-off: see mtbs_export.py. Uses the Earth Engine environment of download_naip_from_gee.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_gee/pipeline/pipeline_config.sh"
module purge
module load $MODULES
export PYTHONNOUSERSITE=1
"$PYTHON" -u -W ignore "$HOME/download-and-count-dead-trees/analysis/mtbs_export.py" "$@"
