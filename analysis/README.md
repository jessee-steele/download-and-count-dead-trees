# One-off analyses and troubleshooting (NOT part of the reproducible workflow)

Diagnostics written while building and checking the Planetary Computer pipeline
(`download_naip_from_pc/pipeline/`). Nothing in the workflow imports or runs these. Most read the
pipeline's outputs on /scratch and print results; job logs (`*.out`) and a few result CSVs/PNGs
sit beside the scripts (logs are not versioned). Dates are 2026.

| Topic (date) | Scripts | Outcome |
|---|---|---|
| PC vs Earth Engine tiles, resampling (Nov 10-12) | `check_resample.py`, `pc_vs_ee.py`, `check_tiletypes.py`, `check_cells.py` | GDAL bilinear smoothed tiles (-15% detections); pipeline switched to point-sampled bilinear, pixel-identical to EE. Quarter-quad cells lie inside every image. |
| min_distance 1 vs 2, dual flags (Nov 12) | `compare_min_distance.py`, `test_min_distance1.sbatch`, `test_dual_md.sbatch`, `verify_dual_md.py`, `verify2.py`, `dup_check.py`/`.sbatch` | md1 primary with md1/md2 flag columns (evaluation in `../evaluation/`); ~0.2% duplicate peaks, all outside the clip cell. |
| Queue waits (Nov 12) | `queue_waits.py` | Waits resolved without changes. |
| "NAIP lines" in hectare maps (Nov 13) | `seam_check.py`, `seam_pairs.py`, `seam_radiometry.py`, `flightline_step.py`, `diag_edges.py`, `diag_infer.py`/`.sbatch`, `centre_edge.py`, `compare_years.py` | Not a clip/aggregation/inference artefact; detections rise from tile centre to edges (AZ strongest, ~0.86 -> 1.22), likely acquisition view geometry. OR 2011 has ~36x fewer detections than later years (imagery look differs). |
| AZ 0.3 m resampling grid phase (Nov 13) | `phase_prep.py`, `diag_phase.py`/`.sbatch` | 0.3-0.7 m grid shifts re-find only 31-58% of points (local ±20%, tile totals ±5%); area-average resampling cuts detections 22-47%. Test tiles in `/scratch/.../AZ_2023/test_resample_phase/`. |
| Position (edge-bias) correction prototype (Nov 13) | `poscorr_prototype.py` | Equal-weight surface over-corrects; density-strata version best compromise; outputs in `/scratch/.../AZ_2023/hectares_poscorr_test*/`. Not adopted yet. |
| NIR-only zero pixels (OR 2012/2014, Nov 14) | `check_nir_zeros.py`, `wait_nir_tile.sh` | Real water/shadow/ocean, not missing data; download check relaxed (pipeline commit f663dcb, 2775e91). |
| Landsat gaps / unreadable scenes (Nov 17-20) | `landsat_gaps.py`, `landsat_gaps_npz.py`, `check_bad_scenes.py` | OR 2012 stripes = Landsat 7 SLC-off (L7-only year, ~1.3% of hectares without a matched value). 17 scenes have a partly unreadable file on PC; tiles finished without that overpass. |
| Dead trees vs NIRv (Nov 24) | `mortality_vs_nirv.py`, `mortality_vs_nirv.sbatch` | Hectares with ≥ 50 dead trees (masked conf map) vs Landsat peak-summer NIRv: table + density plot in `/scratch/rxv7nr/naip_pc/_analysis/`; 6.37 M ha, Spearman ρ −0.12. |
| High-mortality, high-NIRv tiles (Nov 24) | `select_review_tiles.py`, `select_review_tiles.sbatch` | Hectares with ≥ 200 trees and NIRv ≥ the state's 90th percentile at that tree count; top 2 tiles per state (UT, CO, OR, CA, ID) copied with points to `/scratch/rxv7nr/naip_pc/_review/high_mortality_high_nirv/`. UT top tiles are November imagery. |
| OR time series (Nov 24) | `or_timeseries_stack.py`, `or_timeseries_stack.sbatch` | Same 14.31 M Oregon hectares in 2012/14/16/20/22 (water-masked dead trees + Landsat NIRv/SAVI): 47-band stack, per-year summary CSV and figure in `/scratch/rxv7nr/naip_pc/_analysis/or_timeseries/`. Per-year masks via steps 13/14 (`hectares_OR_<Y>_watermasked.tif`). |
| OR change matrix (Nov 24) | `or_change_matrix.py`, `or_change_matrix.sbatch` | Per-hectare 3x3 matrix of dead-tree change (±5) vs matched-NIRv change (±0.02, ~1 SD of change on undisturbed hectares). 2012→2022: of hectares with more dead trees, 43% lost NIRv vs 23% of stable hectares. |
| OR stable-NIRv trajectories (Nov 24) | `or_stable_nirv_trajectory.py`, `or_stable_nirv_trajectory.sbatch`, `or_stable_nirv_trajectory.R` (ggplot2 version, reads the CSV) | Mean dead trees per year on the 7.82 M hectares with matched NIRv within ±0.02 (2012→2022), split by dead-tree change; CSV + PNG in `_analysis/or_timeseries/`. |
| OR stable-NIRv individual hectares (Nov 24) | `or_stable_nirv_spaghetti.py` (+ `.sbatch`, `--replot`), `or_stable_nirv_spaghetti.R` | 500 random hectares per group (seed 2026), one line per hectare + sample mean; long-format CSV in `_analysis/or_timeseries/`. |
| OR high interannual variability tiles (Nov 24) | `select_variable_tiles.py`, `select_variable_tiles.sbatch` | Swing score per hectare (back-and-forth change beyond net change); top quarter-quad m_4411845_ne (3,060 ha with swing >= 100): 5 yearly tiles + points + hectares.gpkg in `/scratch/rxv7nr/naip_pc/_review/high_interannual_variability/`. |
| OR steady increase, stable NIRv tiles (Nov 25) | `select_increase_tiles.py`, `select_increase_tiles.sbatch` | Hectares with dead-tree increase >= 20, NIRv change within +-0.02, low swing and no single-step jump; top quarter-quad with summer flights m_4411929_ne (471 qualifying ha): 5 yearly tiles + points + hectares.gpkg in `/scratch/rxv7nr/naip_pc/_review/increase_stable_nirv_gradual/`. A first run without the step rule picked a one-year 2022 jump site (m_4312009_se) in `.../increase_stable_nirv/`. |
| OR stable-NIRv trajectories by NIRv level (Nov 25) | `or_stable_nirv_by_level.py`, `.R`, `.sbatch` | Stable-NIRv hectares split into terciles of mean date-matched NIRv (cuts 0.101, 0.172) x dead-tree change groups; means, SD-band and percentile-band figures + CSV in `/scratch/rxv7nr/naip_pc/_analysis/or_timeseries/`. |

To rerun one: the scripts take paths/state-years as arguments (see each docstring); run them
through `sbatch` with the environment named in their logs (`$INF_PYTHON` for geopandas/TensorFlow,
`$PYTHON` from `pipeline_config.sh` for rasterio/STAC-only scripts).
