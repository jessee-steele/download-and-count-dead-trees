#!/bin/bash

#SBATCH --job-name=count_dead_trees
#SBATCH --time=99:00:00          # job time limit
#SBATCH --nodes=1                # one node per task
#SBATCH --ntasks=1               # one process per job
#SBATCH --cpus-per-task=1       
#SBATCH --mem=32G
#SBATCH --partition=standard
#SBATCH --mail-user=rxv7nr@virginia.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --constraint=rivanna
#SBATCH --array=0-11%2
#SBATCH --output=logs/%x_%A_%a.out

# ----------------------------
# Environment setup
# ----------------------------

# activate from another environment in Rivanna
# source env/bin/activate
cd ~/download-and-count-dead-trees/count_dead_trees_per_hectare

# ===============================
# Parallelize Counting Trees per Hectare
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

OUT_DIR=/scratch/rxv7nr/trees_by_hectare/
ROI=${ROI[$SLURM_ARRAY_TASK_ID]}

echo "🛰️ Starting rasterization of dead tree count."
python3 count_dead_trees_parallel.py --roi "$ROI" --out_dir "$OUT_DIR"
echo "✅ Completed rasterizing dead tree count."
