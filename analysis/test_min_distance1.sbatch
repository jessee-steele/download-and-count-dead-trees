#!/bin/bash
#SBATCH --job-name=pcnaip_test_md1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# One-tile test: ensemble inference with min_distance 1 on troubleshooting/<tile>.tif,
# written to CO_2021/test_min_distance1/ (pipeline outputs untouched), then compared with
# the pipeline's min_distance 2 points for the same tile.
set -euo pipefail
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1 SM_FRAMEWORK=tf.keras
SID=m_3810658_sw_13_060_20210906
nvidia-smi --query-gpu=name --format=csv,noheader || true
"$INF_PYTHON" -u "$PIPELINE_DIR/05_inference.py" --state CO --year 2021 --root "$NAIP_ROOT" \
    --chunk 0 --chunk_size 40 --tiles "$SID" \
    --tiles_dir "$HOME/download-and-count-dead-trees/troubleshooting" \
    --min_distance 1 --out_subdir test_min_distance1
echo "=== comparison ==="
"$INF_PYTHON" -u "$HOME/download-and-count-dead-trees/analysis/compare_min_distance.py" \
    "$NAIP_ROOT/CO_2021/inference/points/$SID.gpkg" \
    "$NAIP_ROOT/CO_2021/test_min_distance1/points/$SID.gpkg" "$SID"
