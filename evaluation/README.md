# Model evaluation (not part of the workflow)

Accuracy of the detection models on the 137 labelled test images (256 m × 256 m at 1 m, shared by all
five data splits, never used in training). The result CSVs are in this folder; rerunning the scripts
needs the labelled test data and the training repository (`~/us-tree-detection-geo-share` on the
author's account), which are not part of this repo.

| Script | Result | What it measures |
|---|---|---|
| `per_patch_ensemble.py` | `per_patch_ensemble_md1_6m.csv`, `per_ha_ensemble_md1_6m.csv` | the pipeline's 5-model ensemble per test image and per 100 m cell: precision, recall, F1, counts |
| `count_r2.py` | `count_r2_per_patch.csv` | predicted vs labelled dead trees per hectare (R² to the 1:1 line) |
| `compare_min_distance.py` | `results_min_distance*.csv` | peak `min_distance` 1 vs 2 |
| `eval_single_model.py` | `eval_log_*_summary_6m.csv` | one model (e.g. the base model) alone |
| `dummy_all_pixels.py` | `dummy_all_pixels_summary.csv` | a trivial baseline |

Headline (ensemble, 6 m matching distance): precision 0.757, recall 0.738, F1 0.748; dead trees per
hectare R² 0.848 against the 1:1 line (slope 0.96, RMSE 8.1 trees/ha). The per-hectare error model
used to classify dead-tree change is in `../analysis/METHODS_dead_tree_change.md`.
