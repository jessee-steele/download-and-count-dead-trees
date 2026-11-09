#!/bin/bash

#SBATCH --job-name=count_dead_trees
#SBATCH --time=99:00:00          # job time limit
#SBATCH --nodes=1                # one node per task
#SBATCH --ntasks=1               # one process per job
#SBATCH --cpus-per-task=1        # threads used by geemap
#SBATCH --mem=16G               #maximum is around 1400G, which is less than my expected filesize.
#SBATCH --partition=standard
#SBATCH --mail-user=rxv7nr@virginia.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --constraint=rivanna
#SBATCH --output=logs/%x_%A_%a.out

# ----------------------------
# Environment setup
# ----------------------------

# activate from another environment in Rivanna
source env/bin/activate
cd ~/download-and-count-dead-trees/count_dead_trees_per_hectare

#this is a NON-PARALLELIZED VERSION that we will see how long it takes
echo "🛰️ Starting rasterization of dead tree count."
python3 count_dead_trees.py
echo "✅ Completed rasterizing dead tree count."
