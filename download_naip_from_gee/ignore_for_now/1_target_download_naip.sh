#!/bin/bash

#SBATCH --job-name=naip_co
#SBATCH --time=12:00:00 #changed down from 24 hrs
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --partition=gpu
#SBATCH --constraint="a6000|a100|a40"  #previously allowed: v100; the env issue is from v100; not sure abt others.
#SBATCH --mem=30G
#SBATCH --gres=gpu:1
#SBATCH --mail-user=rxv7nr@virginia.edu
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL
#SBATCH --output=logs/%x_%A.out

# ----------------------------
# Environment setup
# ----------------------------

module purge
module load gcc/11.4.0  
module load openmpi/4.1.4 
module load python/3.11.4

cd ~/download_naip_from_gee
source env_naip/bin/activate
export PYTHONNOUSERSITE=1

# ===============================
# NAIP target download (using csv)
# ===============================


python3 -u targeted_download_naip.py \
    --csv test_set_download_naip_tile.csv \
    --out_dir /scratch/rxv7nr/NAIP_targeted \
    --scale 1

wait  # Wait for all background jobs to finish
