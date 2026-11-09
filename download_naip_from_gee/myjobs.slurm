#!/bin/bash

#SBATCH --job-name=naip_co
#SBATCH --time=99:00:00          # job time limit
#SBATCH --nodes=1                # one node per task
#SBATCH --ntasks=1               # one process per job
#SBATCH --cpus-per-task=16        # threads used by geemap
#SBATCH --mem=32G
#SBATCH --partition=standard
#SBATCH --mail-user=rxv7nr@virginia.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --constraint=rivanna
#SBATCH --array=0-11%2 # run N states in parallel at a time
#SBATCH --output=logs/%x_%A_%a.out

# ----------------------------
# Environment setup
# ----------------------------

cd ~/download-and-count-dead-trees/download_naip_from_gee
source env/bin/activate

# Define states and years (aligning with your 1_batch_download_naip.sh)
# ===============================
# NAIP download batch (state-year pairs)
# ===============================

ROI=(\
co_polygon1 \
co_polygon2 \
co_polygon3 \
co_polygon4 \
co_polygon5 \
co_polygon6 \
co_polygon7 \
co_polygon8 \
co_polygon9 \
co_polygon10 \
co_polygon11 \
co_polygon12 \
)

# Safety check to avoid out-of-range indices
if [ ${SLURM_ARRAY_TASK_ID} -ge ${#ROI[@]} ]; then
  echo "No ROI for index ${SLURM_ARRAY_TASK_ID}"
  exit 0
fi

OUT_DIR=/scratch/rxv7nr/NAIP_0.6m
ROI=${ROI[$SLURM_ARRAY_TASK_ID]}

echo "🛰️ Starting NAIP download for CO 2021 ($ROI)"
python3 0_download_naip.py --state "CO" --year 2021 --roi "$ROI" --scale 0.6 --out_dir "$OUT_DIR"
echo "✅ Completed NAIP download for CO 2021 ($ROI)"
