# Python environments

The environments are not stored in git (they are several GB and tied to the account that built
them). This folder holds the exact package versions used in the 2026 run and a script that rebuilds
them on Rivanna:

```bash
ijob -A <allocation> -p standard -c 4 --mem=16G -t 2:00:00   # installing is too heavy for the login node
bash envs/setup_envs.sh                     # all three, into envs/<name>/
bash envs/setup_envs.sh tree_detection      # or only some
```

| Environment | Built from | Python | Used by |
|---|---|---|---|
| `envs/tree_detection` | `tree_detection.requirements.txt` | 3.11.4 (conda, `miniforge` module) | steps 5-11, 13, 14 and most analyses: TensorFlow 2.18 with its CUDA libraries (pip wheels), rasterio, geopandas, scikit-image |
| `envs/naip_pc` | `naip_pc.requirements.txt` | 3.13 (`python/3.13.11` module, venv) | steps 1-4 and 12: Planetary Computer, downloads, Landsat |
| `envs/naip` | `naip_ee.requirements.txt` | 3.13 (`python/3.13.11` module, venv) | step 00 only: NLCD masks from Earth Engine (skip it if you will not run step 00) |

The jobs load the matching modules themselves (`MODULES`, `INF_MODULES` in `pipeline_config.sh`) and
set `PYTHONNOUSERSITE=1`, so packages in `~/.local` are never picked up.

Built them somewhere else (or already have an equivalent environment)? Point the pipeline at it in
`download_naip_from_pc/pipeline/pipeline_config.local.sh`: `INF_ENV=...`, `ENV_DIR=...`, `EE_ENV=...`
(each the environment's folder, which contains `bin/python`).

If a pinned version can no longer be installed, the important pins are tensorflow 2.18.0 / keras 3
(the weights were saved with them), rasterio, geopandas, numpy 2.x; the rest can float.
