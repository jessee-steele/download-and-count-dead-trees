#!/usr/bin/env python3
"""
Per-patch agreement between labelled and predicted dead-tree counts for the 5-model
ensemble (mean heatmap) on the 137 shared test patches, min_distance 1 vs 2, peak 0.35.

Reports, for counts per patch and for density (trees/ha over the patch's valid pixels):
  * OLS fit predicted = a + b * labelled: slope, intercept, R^2 (= squared Pearson r);
  * R^2 against the 1:1 line (1 - SS(pred - lab) / SS(lab - mean)), i.e. how well the
    predictions themselves match without a fitted correction;
  * RMSE, mean bias.
Writes evaluation/count_r2_per_patch.csv (one row per patch).
Same inputs and peak finding as compare_min_distance.py (read-only use of the geo-share repo).
"""
import os
import sys

GEO = os.path.expanduser("~/us-tree-detection-geo-share")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv += ["--config", "config_ensemble_spe500"]
sys.path.insert(0, os.path.join(HERE, "..", "inference"))
sys.path.insert(0, GEO)

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from utils.segmentation import find_peaks  # noqa: E402

NAME = "log_vgg_bs12_spe500_fp0d7_att0d1_reg0_foc0d7_scl0d5_aug_unit_prepared_1m_mixed_3sd_split{}_frac1_FINETUNE_freeze0"
PV = 0.35


def stats(x, y):
    b, a = np.polyfit(x, y, 1)
    r2_fit = np.corrcoef(x, y)[0, 1] ** 2
    r2_11 = 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2)
    return {"slope": b, "intercept": a, "r2_fit": r2_fit, "r2_1to1": r2_11,
            "rmse": np.sqrt(np.mean((y - x) ** 2)), "mean_bias": np.mean(y - x)}


with h5py.File(os.path.join(GEO, "prepared_1m_mixed_3sd_split1_frac1_FINETUNE.hdf5"), "r") as f:
    gts = f["test/gt"][:]
    images = f["test/images"][:]
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["test/names"][:]]
preds = np.mean(np.stack([np.load(os.path.join(GEO, "saved_models", NAME.format(k), "evaluation_test_preds.npy"))
                          for k in range(1, 6)]), axis=0)
area_ha = np.count_nonzero(images[..., 0], axis=(1, 2)) / 10_000   # 1 m pixels, as evaluate_split.py

df = pd.DataFrame({"patch": names, "area_ha": area_ha, "labelled": [(g > 0).sum() for g in gts]})
for md in (1, 2):
    df[f"pred_md{md}"] = [len(find_peaks(p, method="peak", min_distance=md, threshold_abs=PV,
                                         threshold_rel=None, h_value=0.2)[0]) for p in preds]
df.to_csv(os.path.join(HERE, "count_r2_per_patch.csv"), index=False)

print(f"Ensemble, {len(df)} test patches, peak {PV}; labelled trees per patch: "
      f"mean {df.labelled.mean():.1f}, median {df.labelled.median():.0f}, max {df.labelled.max()}; "
      f"patch area mean {df.area_ha.mean():.2f} ha")
rows = []
for unit, scale in (("count per patch", np.ones(len(df))), ("trees per ha", df.area_ha.to_numpy())):
    x = df.labelled.to_numpy() / scale
    for md in (1, 2):
        rows.append({"unit": unit, "min_distance": md, **stats(x, df[f"pred_md{md}"].to_numpy() / scale)})
out = pd.DataFrame(rows)
print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
