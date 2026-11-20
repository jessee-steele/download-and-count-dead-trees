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
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1
echo "Land-cover fraction on $(hostname) at $(date): $*"
"$INF_PYTHON" -u "$PIPELINE_DIR/13_landcover_fraction.py" --root "$NAIP_ROOT" "$@"
