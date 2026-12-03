#!/bin/bash
#SBATCH --job-name=pcnaip_nlcd
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# One-time NLCD 2008 export from Earth Engine for the states in STATES (00_export_nlcd.py).
# --partition, --account, --output, --mail-* are set by submit.sh. Requires: STATES; optional
# PRODUCT=forest (default) or landcover; NLCD_YEAR (default 2008; other years = Annual NLCD land cover).

set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $MODULES

echo "NLCD ${NLCD_YEAR:-2008} ${PRODUCT:-forest} for: ${STATES} on $(hostname) at $(date)"
"$EE_PYTHON" -u "$PIPELINE_DIR/00_export_nlcd.py" --root "$NAIP_ROOT" --product "${PRODUCT:-forest}" --nlcd_year "${NLCD_YEAR:-2008}" $STATES
