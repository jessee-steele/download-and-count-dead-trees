#!/bin/bash
#SBATCH --job-name=pcnaip_verify
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
# --partition, --account, --output, --mail-*, --dependency are set by submit.sh
# Requires: STATE, YEAR; optional RECHECK=1

set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $MODULES

echo "PC verify ${STATE} ${YEAR} on $(hostname) at $(date)"
"$PYTHON" -u "$PIPELINE_DIR/03_verify_downloads.py" --state "$STATE" --year "$YEAR" \
    --root "$NAIP_ROOT" --scale "$SCALE" ${RECHECK:+--recheck}
