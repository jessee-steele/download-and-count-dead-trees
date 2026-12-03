# NAIP dead-tree pipeline (Planetary Computer)

Reproducible workflow: NAIP tiles from Microsoft Planetary Computer → ensemble dead-tree
detection → dead trees per hectare (EPSG:5070, 100 m) → multi-state maps at 100 m / 1 km / 5 km,
plus matched Landsat NIRv/SAVI per hectare. Everything in this folder is part of the workflow;
one-off diagnostics live in `../../analysis/`, legacy code in `../../legacy/`.

All heavy work runs through `sbatch` (Rivanna rule: nothing heavy on the login node).
Settings: `pipeline_config.sh` (partitions, environments, data root `$NAIP_ROOT`, default
`/scratch/$USER/naip_pc`, log root `../../logs/pc/<ST_YEAR>/`); your own values (allocation, data root,
...) go in `pipeline_config.local.sh` (copy `pipeline_config.local.example.sh`). State-years: `targets.csv`
(see `targets.example.csv`). Setup, environments, model weights and which steps you need: `../../README.md`.
Entry point: `./submit.sh` (run it without arguments for help).

To improve readability of this file on Rivanna, view using `Open With` and `Markdown Preview`.

## Steps and order

| Step | Script | Job file | How to run | Output (under the data root) |
|---|---|---|---|---|
| 00 | `00_export_nlcd.py` | `nlcd.sbatch` | `./submit.sh nlcd ST` (forest; also done by `run`), `./submit.sh nlcd --landcover ST` | `_reference/nlcd2008_forest/<ST>.tif`, `_reference/nlcd2008_landcover/<ST>.tif` |
| 00 | `00_list_years.py` | — | `./submit.sh years ST` (light query) | printed |
| 00 | `00_get_state_boundaries.py` | `state_boundaries.sbatch` | `./submit.sh boundaries` | `_reference/state_boundaries/target_states_cb<year>*.shp` |
| 1 | `01_build_manifest.py` | `manifest.sbatch` | `./submit.sh run` / `manifest ST YEAR` | `<ST_YEAR>/manifest.csv` |
| 1b | `01b_manifest_from_tiles.py` | `manifest_local.sbatch` | `./submit.sh local ST YEAR DIR` (tiles you already have; replaces 00-3, then chains 5-7) | `<ST_YEAR>/manifest.csv`, `tiles/` (links), `manifest_rejected.csv` |
| 2 | `02_download_tiles.py` | `download.sbatch` (array), `redo_failed_downloads.sbatch` | `run` / `download ST YEAR` | `<ST_YEAR>/tiles/*.tif` (1 m), `ledger/` |
| 3 | `03_verify_downloads.py` | `verify.sbatch` | chained after 2 | `<ST_YEAR>/status.csv`, `failed_tiles.txt` |
| 4 | `04_status.py` | — | `./submit.sh status` | printed |
| 5 | `05_inference.py` | `inference.sbatch` (GPU array) | chained by `run` | `<ST_YEAR>/inference/points/*.gpkg` (md1 + md2 flags) |
| 6 | `06_clip_points.py` | `clip_points.sbatch` | chained | `<ST_YEAR>/inference/points_clipped/*.gpkg` |
| 7 | `07_aggregate_hectares.py` | `hectares.sbatch` | chained | `<ST_YEAR>/hectares/hectares_<ST>_<YEAR>.tif` |
| 8 | `08_confidence_stats.py` | `confstats.sbatch`, `confstats_template.sbatch` | `./submit.sh confstats ST YEAR`; on a merged map `./submit.sh confstats_template [TIF]` | `<ST_YEAR>/hectares/conf_stats_<ST>_<YEAR>.tif`; `_merged/<map>_conf.tif` (+ conf_mean, conf_median, conf_std) |
| 12 | `12_landsat_vi.py` | `landsat_vi.sbatch` | `./submit.sh landsat [N] ST_YEAR ...` | `<ST_YEAR>/landsat_vi/landsat_vi_<ST>_<YEAR>.tif` |
| 9 | `09_merge_states.py` | `merge.sbatch` | `./submit.sh merge [--product landsat_vi]` | `_merged/hectares_merged_md1.tif`, `_merged/landsat_vi_merged.tif` |
| 10 | `10_clip_to_boundary.py` | `clip_boundary.sbatch` | `./submit.sh boundary [--input TIF]` | `_merged/<name>_clipped.tif` |
| 11 | `11_aggregate_coarse.py` | `aggregate_coarse.sbatch` | `./submit.sh coarse [--input TIF] [--cell_km 1,5]` | `_merged/<name>_<N>km.tif` |
| 13 | `13_landcover_fraction.py` | `landcover_fraction.sbatch` | `./submit.sh landcover [--template TIF \| --state ST --year YEAR]` (after `nlcd --landcover`) | `_merged/water_frac_<template>.tif`, `<ST_YEAR>/hectares/water_frac_<ST>_<YEAR>.tif` |
| 14 | `14_apply_mask.py` | `apply_mask.sbatch` | `./submit.sh mask [--input TIF] [--threshold 0.75]` | `_merged/<input>_watermasked.tif` (water_frac >= 0.75 -> no data) |

**Run order.** `./submit.sh run` does 00 (NLCD) and 1 → 7 for every state-year in `targets.csv`
(chained, retry by rerunning it). Step 12 (Landsat) needs step 7's hectare grid of the same
state-year and is run separately. Steps 9 → 10 → 11 are multi-state post-processing, run once per
product after the state-years are complete; step 10 needs the state boundaries (00):

```
./submit.sh run                                   # 1-7, per state-year (chained)
./submit.sh landsat 32 OR_2022 CA_2022 ...        # 12, per state-year (optional)
./submit.sh boundaries                            # 00, once
./submit.sh merge                                 # 9   dead trees
./submit.sh boundary                              # 10  -> _merged/hectares_merged_md1_clipped.tif
./submit.sh coarse                                # 11  -> _1km / _5km
./submit.sh merge --product landsat_vi            # 9   Landsat
./submit.sh boundary --input $NAIP_ROOT/_merged/landsat_vi_merged.tif
./submit.sh coarse --input $NAIP_ROOT/_merged/landsat_vi_merged_clipped.tif
```
(The numbers reflect the order the steps were written in; 12 runs before 9-11 for Landsat.)
Masking and confidence (dead-tree map): after step 10, run 8 in template mode on the clipped map,
then 13 -> 14 (14 masks every band, including the confidence bands), then 11 on the masked map:
```
./submit.sh confstats_template $NAIP_ROOT/_merged/hectares_merged_md1_clipped.tif  # 8
./submit.sh nlcd --landcover CO ID ...            # 00, once
./submit.sh landcover                             # 13  water_frac on the clipped map's grid
./submit.sh mask --input $NAIP_ROOT/_merged/hectares_merged_md1_clipped_conf.tif \
                 --mask $NAIP_ROOT/_merged/water_frac_hectares_merged_md1_clipped.tif  # 14
./submit.sh coarse --input <masked map>           # 11
```
(In the 2026 run step 8 was applied after masking, to hectares_merged_md1_clipped_watermasked.tif.)
Steps 9-11 are generic: any map on the 100 m hectare grid with named bands works; step 11 sums
dead-tree counts (`--mode trees`) and takes weighted means of everything else (`--mode mean`,
automatic for maps without an `n_trees` band).

## Shared code and settings
- `pc_common.py` — paths, manifest loading, tile validation (incl. NIR-only zeros rule), ledgers.
- `pipeline_config.sh` — account, partitions, environments, concurrency, data and log roots.
- `models/spe500/` (or `$MODELS_DIR`) — the 5 ensemble weights (`best.weights.h5`, not in git;
  `SHA256SUMS` checked by step 5); model code in `../../inference/` (unchanged copy of the
  tree-detection project's code).
- Environments (recipes and `setup_envs.sh` in `../../envs/`): `envs/naip_pc` (`$PYTHON`) for steps
  1-4, 12 and `redo_failed_downloads`; `envs/naip` (`$EE_PYTHON`, Earth Engine) for the NLCD export;
  `envs/tree_detection` (`$INF_PYTHON`) for steps 5-11, 13, 14 and the state boundaries.

## Key settings (decided during the 2026 run; details in the script docstrings)
- Resampling to 1 m: point-sampled bilinear (matches the Earth Engine training patches).
- Peaks: threshold 0.35, `min_distance` 1 (primary; md2 flagged too), 5-model ensemble.
- Merge rule (9): newest year per state (CO 2023 excluded); per-cell mean where states overlap.
- Landsat (12): Collection 2 L2, Tier 1; TM/ETM+ harmonised to OLI (Roy et al. 2016); no
  Landsat 7 from 2022; matched ±16 days of the NAIP date (±32 days if no valid overpasses within
  16 days) + Jul-Aug median.
