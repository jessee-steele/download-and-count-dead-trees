#!/bin/bash
# Wait until a tile is accepted with NIR-only zeros, then submit check_nir_zeros.py on up to 3 such tiles.
until L=$(grep -h "NIR-only" /scratch/rxv7nr/naip_pc/OR_*/ledger/*.csv 2>/dev/null | head -3) && [ -n "$L" ]; do sleep 300; done
source "$HOME/download-and-count-dead-trees/download_naip_from_pc/pipeline/pipeline_config.sh"
A=$HOME/download-and-count-dead-trees/analysis
F=""
while IFS=, read -r t tid sid rest; do
  for d in /scratch/rxv7nr/naip_pc/OR_*; do [ -f "$d/tiles/$sid.tif" ] && F="$F $d/tiles/$sid.tif"; done
done <<<"$L"
J=$(sbatch --parsable --account=$ACCOUNT --partition=standard --time=00:30:00 --mem=24G --cpus-per-task=2 \
    --job-name=nircheck --output=$A/%x_%j.out \
    --wrap="module purge; module load $INF_MODULES; export PYTHONNOUSERSITE=1; $INF_PYTHON -u $A/check_nir_zeros.py $F")
echo "submitted nircheck $J on:$F"
until [ -z "$(squeue -h -j $J 2>/dev/null)" ]; do sleep 30; done
echo "nircheck $J finished: $A/nircheck_$J.out"
