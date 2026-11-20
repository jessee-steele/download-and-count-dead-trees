#!/bin/bash
#SBATCH --job-name=dupcheck
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge; module load $INF_MODULES; export PYTHONNOUSERSITE=1
R=/scratch/rxv7nr/naip_pc/CO_2021; S=m_3810658_sw_13_060_20210906
"$INF_PYTHON" -u $HOME/download-and-count-dead-trees/analysis/verify2.py $R/test_dual_md/points/$S.gpkg $R/inference/points/$S.gpkg $R/test_min_distance1/points/$S.gpkg
