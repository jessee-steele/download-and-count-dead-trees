#!/bin/bash
#SBATCH --job-name=pcnaip_inference
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# --array, --partition, --constraint, --account, --output, --mail-* are set by submit.sh
# Requires: STATE, YEAR, CHUNK_SIZE; optional INF_ARGS (extra 05_inference.py options)

set -euo pipefail
CFG="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-.}}/pipeline_config.sh"   # PIPELINE_DIR is exported by submit.sh
[ -f "$CFG" ] || { echo "pipeline_config.sh not found ($CFG): submit through submit.sh, or sbatch from the pipeline folder"; exit 1; }
source "$CFG"
module purge
module load $INF_MODULES
export PYTHONNOUSERSITE=1          # as in myjob_inference.slurm: no packages from ~/.local
export SM_FRAMEWORK=tf.keras

echo "PC inference ${STATE} ${YEAR} chunk ${SLURM_ARRAY_TASK_ID} (size ${CHUNK_SIZE}) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# shellcheck disable=SC2086
"$INF_PYTHON" -u "$PIPELINE_DIR/05_inference.py" \
    --state "$STATE" --year "$YEAR" --root "$NAIP_ROOT" \
    --chunk "$SLURM_ARRAY_TASK_ID" --chunk_size "$CHUNK_SIZE" ${INF_ARGS:-}
