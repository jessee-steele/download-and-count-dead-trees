#!/bin/bash
#SBATCH --job-name=naip_manifest
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
# --partition, --account, --output, --mail-* are set by submit.sh from pipeline_config.sh
# Requires: STATE, YEAR (passed with --export by submit.sh)

set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_gee/pipeline/pipeline_config.sh"
module purge
module load $MODULES

echo "Manifest for ${STATE} ${YEAR} on $(hostname) at $(date)"
"$PYTHON" -u "$PIPELINE_DIR/01_build_manifest.py" --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT" ${OVERWRITE:+--overwrite}
