#!/bin/bash
# Build the pipeline's Python environments on Rivanna from the pinned recipes in this folder.
#
#   tree_detection   steps 5-11, 13, 14 (inference on GPU, rasters)   Python 3.11.4 (conda) + tree_detection.requirements.txt
#   naip_pc          steps 1-4, 12 (NAIP downloads, Landsat)            Python 3.13 module   + naip_pc.requirements.txt
#   naip             step 00 only (NLCD masks from Earth Engine)        Python 3.13 module   + naip_ee.requirements.txt
#
# Usage (from anywhere; ~15-30 min, several GB in total, mostly TensorFlow + CUDA libraries):
#   bash envs/setup_envs.sh                     # all three, into envs/<name>/ of this repo
#   bash envs/setup_envs.sh tree_detection      # only some of them
# Installing is too heavy for the login node: run it in an interactive job, e.g.
#   ijob -A <allocation> -p standard -c 4 --mem=16G -t 2:00:00
# Environments built elsewhere: set INF_ENV / ENV_DIR / EE_ENV in pipeline_config.local.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHICH=("$@"); [ ${#WHICH[@]} -gt 0 ] || WHICH=(tree_detection naip_pc naip)
type module >/dev/null 2>&1 || source /etc/profile

for name in "${WHICH[@]}"; do
  dest="$HERE/$name"
  if [ -x "$dest/bin/python" ]; then echo "$name: already exists at $dest (delete it to rebuild)"; continue; fi
  echo "== $name -> $dest"
  module purge
  case $name in
    tree_detection)
      module load miniforge/26.9.4
      conda create -y --prefix "$dest" python=3.11.4 pip
      PYTHONNOUSERSITE=1 "$dest/bin/pip" install --no-cache-dir -r "$HERE/tree_detection.requirements.txt"
      ;;
    naip_pc|naip)
      module load gcc/14.2.0 python/3.13.11
      python -m venv "$dest"
      req="$HERE/naip_pc.requirements.txt"; [ "$name" = naip ] && req="$HERE/naip_ee.requirements.txt"
      PYTHONNOUSERSITE=1 "$dest/bin/pip" install --no-cache-dir -r "$req"
      ;;
    *) echo "unknown environment: $name (tree_detection, naip_pc, naip)"; exit 1 ;;
  esac
done

# Quick checks (imports only; the GPU is checked by the first inference job)
for name in "${WHICH[@]}"; do
  module purge
  case $name in
    tree_detection) module load gcc/11.4.0 openmpi/4.1.4
                    PYTHONNOUSERSITE=1 "$HERE/$name/bin/python" -c "import tensorflow as tf, rasterio, geopandas, skimage; print('tree_detection ok, TensorFlow', tf.__version__)" ;;
    naip_pc)        module load gcc/14.2.0 python/3.13.11
                    "$HERE/$name/bin/python" -c "import rasterio, pystac_client, planetary_computer; print('naip_pc ok')" ;;
    naip)           module load gcc/14.2.0 python/3.13.11
                    "$HERE/$name/bin/python" -c "import ee, geemap; print('naip (Earth Engine) ok')" ;;
  esac
done
