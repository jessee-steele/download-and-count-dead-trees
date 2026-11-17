#!/usr/bin/env python3
"""
Per-patch test results of the pipeline's ensemble (mean heatmap of the 5 spe500 models),
peak threshold 0.35, min_distance 1 (the pipeline's primary setting), on the 137 test patches
shared by all 5 splits (no model saw them in training).

Matching exactly as utils.evaluate.evaluate / evaluate_split.py: peaks by
utils.segmentation.find_peaks (method "peak"), labelled trees = gt > 0, Hungarian matching
(utils.evaluate.find_matching) with max_distance 10 px (10 m).

Writes evaluation/per_patch_ensemble_md1.csv, one row per patch:
  patch, state, year, area_ha (valid 1 m pixels / 10,000, as evaluate_split.py),
  actual_trees, predicted_trees, actual_trees_per_ha, predicted_trees_per_ha,
  tp, fp, fn, precision, recall, f1
precision = tp / (tp + fp) (empty when nothing was predicted), recall = tp / (tp + fn)
(empty when nothing is labelled), f1 = 2 tp / (2 tp + fp + fn) (empty when both are 0).
Read-only use of ~/us-tree-detection-geo-share.
"""
import os
import re
import sys

GEO = os.path.expanduser("~/us-tree-detection-geo-share")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv += ["--config", "config_ensemble_spe500"]
sys.path.insert(0, os.path.join(HERE, "..", "inference"))
sys.path.insert(0, GEO)

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from utils.evaluate import find_matching  # noqa: E402
from utils.segmentation import find_peaks  # noqa: E402

NAME = "log_vgg_bs12_spe500_fp0d7_att0d1_reg0_foc0d7_scl0d5_aug_unit_prepared_1m_mixed_3sd_split{}_frac1_FINETUNE_freeze0"
PV, MD, MAXD = 0.35, 1, 10

with h5py.File(os.path.join(GEO, "prepared_1m_mixed_3sd_split1_frac1_FINETUNE.hdf5"), "r") as f:
    gts = f["test/gt"][:]
    images = f["test/images"][:]
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["test/names"][:]]
# the 137 test patches are identical (same order) in all 5 splits
for k in range(2, 6):
    with h5py.File(os.path.join(GEO, f"prepared_1m_mixed_3sd_split{k}_frac1_FINETUNE.hdf5"), "r") as f:
        nk = [n.decode() if isinstance(n, bytes) else str(n) for n in f["test/names"][:]]
    assert nk == names, f"split{k} test patches differ"
preds = np.mean(np.stack([np.load(os.path.join(GEO, "saved_models", NAME.format(k), "evaluation_test_preds.npy"))
                          for k in range(1, 6)]), axis=0)
area_ha = np.count_nonzero(images[..., 0], axis=(1, 2)) / 10_000

rows = []
for name, gt, pred, area in zip(names, gts, preds, area_ha):
    gr, gc = np.where(gt > 0)
    gt_idx = np.stack([gr, gc], axis=-1)
    pr_idx, _ = find_peaks(pred, method="peak", min_distance=MD, threshold_abs=PV, threshold_rel=None, h_value=0.2)
    tp, fp, fn, _ = find_matching(gt_idx, pr_idx, MAXD)
    m = re.match(r"image_\d+_([A-Z]{2})_(\d{4})", name)
    rows.append({
        "patch": name, "state": m.group(1) if m else "", "year": int(m.group(2)) if m else "",
        "area_ha": round(area, 4), "actual_trees": len(gt_idx), "predicted_trees": len(pr_idx),
        "actual_trees_per_ha": len(gt_idx) / area if area else np.nan,
        "predicted_trees_per_ha": len(pr_idx) / area if area else np.nan,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
    })
df = pd.DataFrame(rows)
out = os.path.join(HERE, "per_patch_ensemble_md1.csv")
df.to_csv(out, index=False, float_format="%.4f")

T = df[["tp", "fp", "fn"]].sum()
P, R = T.tp / (T.tp + T.fp), T.tp / (T.tp + T.fn)
print(f"{len(df)} test patches (ensemble, peak {PV}, min_distance {MD}, match <= {MAXD} m); wrote {out}")
print(f"pooled: TP {T.tp}, FP {T.fp}, FN {T.fn}; precision {P:.3f}, recall {R:.3f}, F1 {2 * P * R / (P + R):.3f}")
print(f"actual {df.actual_trees.sum()}, predicted {df.predicted_trees.sum()} trees; "
      f"patches with no labelled trees {(df.actual_trees == 0).sum()}, with no predictions {(df.predicted_trees == 0).sum()}")
print("by state-year: " + ", ".join(f"{s} {y}: {n}" for (s, y), n in df.groupby(["state", "year"]).size().items()))
