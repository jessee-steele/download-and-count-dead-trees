#!/bin/bash
#SBATCH --job-name=pcnaip_landcover
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
# Step 13: share of each hectare in NLCD 2008 classes (default open water -> water_frac).
# Usage: sbatch --account=... --partition=standard --output=... jobs/landcover_fraction.sbatch [13_landcover_fraction.py args]
set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "Land-cover fraction on $(hostname) at $(date): $*"
"$INF_PYTHON" -u "$PIPELINE_DIR/13_landcover_fraction.py" --root "$NAIP_ROOT" "$@"
