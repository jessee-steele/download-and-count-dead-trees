#!/bin/bash
#SBATCH --job-name=pcnaip_test_dualmd
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# One-tile test of 05_inference.py.new (md1 primary + md2 flags) on troubleshooting/<tile>.tif,
# written to CO_2021/test_dual_md/, verified against the single-setting runs.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1 SM_FRAMEWORK=tf.keras
SID=m_3810658_sw_13_060_20210906
"$INF_PYTHON" -u "$PIPELINE_DIR/05_inference.py.new" --state CO --year 2021 --root "$NAIP_ROOT" \
    --chunk 0 --chunk_size 40 --tiles "$SID" \
    --tiles_dir "$HOME/download-and-count-dead-trees/troubleshooting" --out_subdir test_dual_md
echo "=== verification ==="
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/verify_dual_md.py" \
    "$NAIP_ROOT/CO_2021/test_dual_md/points/$SID.gpkg" \
    "$NAIP_ROOT/CO_2021/inference/points/$SID.gpkg" \
    "$NAIP_ROOT/CO_2021/test_min_distance1/points/$SID.gpkg" \
    "$PIPELINE_DIR/07_aggregate_hectares.py.new"
