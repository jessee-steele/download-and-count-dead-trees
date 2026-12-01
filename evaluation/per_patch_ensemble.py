#!/usr/bin/env python3
"""
Per-patch test results of the pipeline's ensemble (mean heatmap of the 5 spe500 models),
peak threshold 0.35, min_distance 1 (the pipeline's primary setting), on the 137 test patches
shared by all 5 splits (no model saw them in training).

Matching exactly as utils.evaluate.evaluate / evaluate_split.py: peaks by
utils.segmentation.find_peaks (method "peak"), labelled trees = gt > 0, Hungarian matching
(utils.evaluate.find_matching) within --max_distance px (default 6 = 6 m; the first version of
this file, per_patch_ensemble_md1.csv, used 10 m).

Writes evaluation/per_patch_ensemble_md1.csv, one row per patch:
  patch, state, year, area_ha (valid 1 m pixels / 10,000, as evaluate_split.py),
  actual_trees, predicted_trees, actual_trees_per_ha, predicted_trees_per_ha,
  tp, fp, fn, precision, recall, f1
precision = tp / (tp + fp) (empty when nothing was predicted), recall = tp / (tp + fn)
(empty when nothing is labelled), f1 = 2 tp / (2 tp + fp + fn) (empty when both are 0).
Confidence of the predicted points (the ensemble heatmap value at each peak, the "conf" the
pipeline writes to its point files):
  conf_mean, conf_median, conf_std   over all predicted points of the patch (std ddof 0)
  per-hectare: the patch is cut into 100 m cells from its top-left corner (3 x 3 cells for a
  256 m patch: 4 full hectares, 4 edge cells of 0.56 ha and a corner cell of 0.31 ha; patches
  are not georeferenced here, so the cells are patch-local, not the map's 100 m grid). For each
  cell with >= 1 predicted point: mean and median conf; then over those cells
  ha_conf_mean_mean, ha_conf_mean_median     mean / median of the per-cell mean conf
  ha_conf_median_mean, ha_conf_median_median mean / median of the per-cell median conf
  n_ha_with_points                           number of cells used
All empty where the patch has no predicted points.
Also writes per_ha_ensemble_md1_<d>m.csv: labelled and predicted points in each FULL 100 m x 100 m cell of each
patch (patch-local cells; 2 x 2 per 256 m patch; cells with any no-data pixel are left out), the basis for the
per-hectare count error used to set the dead-tree change margin (analysis/or_nirv_change_classes.py).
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
import argparse  # noqa: E402
_ap = argparse.ArgumentParser()
_ap.add_argument("--max_distance", type=float, default=6, help="Matching distance in px (= m); was 10 before 2026-11-28")
_ap.add_argument("--config")
_A = _ap.parse_args()
PV, MD, MAXD = 0.35, 1, _A.max_distance
HA = 100                     # px (1 m) per hectare side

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

rows, harows = [], []
for name, gt, pred, area, img in zip(names, gts, preds, area_ha, images):
    gr, gc = np.where(gt > 0)
    gt_idx = np.stack([gr, gc], axis=-1)
    pr_idx, pr_conf = find_peaks(pred, method="peak", min_distance=MD, threshold_abs=PV, threshold_rel=None, h_value=0.2)
    pr_conf = np.asarray(pr_conf, dtype=np.float64)
    cs = {}
    if len(pr_conf):
        cell = (pr_idx[:, 0] // HA) * 100 + pr_idx[:, 1] // HA
        cm = np.array([pr_conf[cell == c].mean() for c in np.unique(cell)])
        cmed = np.array([np.median(pr_conf[cell == c]) for c in np.unique(cell)])
        cs = {"conf_mean": pr_conf.mean(), "conf_median": np.median(pr_conf), "conf_std": pr_conf.std(),
              "ha_conf_mean_mean": cm.mean(), "ha_conf_mean_median": np.median(cm),
              "ha_conf_median_mean": cmed.mean(), "ha_conf_median_median": np.median(cmed),
              "n_ha_with_points": len(cm)}
    tp, fp, fn, _ = find_matching(gt_idx, pr_idx, MAXD)
    H, W = gt.shape[:2]
    for i in range(H // HA):
        for j in range(W // HA):
            if np.count_nonzero(img[i * HA:(i + 1) * HA, j * HA:(j + 1) * HA, 0]) < HA * HA:
                continue
            ing = (gr // HA == i) & (gc // HA == j)
            inp = (pr_idx[:, 0] // HA == i) & (pr_idx[:, 1] // HA == j) if len(pr_idx) else np.zeros(0, bool)
            harows.append({"patch": name, "cell": f"{i}_{j}", "actual": int(ing.sum()), "predicted": int(inp.sum())})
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
        **{k: cs.get(k, np.nan) for k in ["conf_mean", "conf_median", "conf_std", "ha_conf_mean_mean",
                                           "ha_conf_mean_median", "ha_conf_median_mean", "ha_conf_median_median",
                                           "n_ha_with_points"]},
    })
df = pd.DataFrame(rows)
out = os.path.join(HERE, "per_patch_ensemble_md1.csv" if MAXD == 10 else f"per_patch_ensemble_md1_{MAXD:g}m.csv")
df.to_csv(out, index=False, float_format="%.4f")
ha_out = os.path.join(HERE, f"per_ha_ensemble_md1_{MAXD:g}m.csv")
pd.DataFrame(harows).to_csv(ha_out, index=False)
print(f"wrote {ha_out}: {len(harows)} full hectares")

T = df[["tp", "fp", "fn"]].sum()
P, R = T.tp / (T.tp + T.fp), T.tp / (T.tp + T.fn)
print(f"{len(df)} test patches (ensemble, peak {PV}, min_distance {MD}, match <= {MAXD} m); wrote {out}")
print(f"pooled: TP {T.tp}, FP {T.fp}, FN {T.fn}; precision {P:.3f}, recall {R:.3f}, F1 {2 * P * R / (P + R):.3f}")
print(f"actual {df.actual_trees.sum()}, predicted {df.predicted_trees.sum()} trees; "
      f"patches with no labelled trees {(df.actual_trees == 0).sum()}, with no predictions {(df.predicted_trees == 0).sum()}")
print("by state-year: " + ", ".join(f"{s} {y}: {n}" for (s, y), n in df.groupby(["state", "year"]).size().items()))
c = df[df.predicted_trees > 0]
print(f"conf over patches with predictions ({len(c)}): conf_mean p10/p50/p90 "
      f"{np.round(np.percentile(c.conf_mean, [10, 50, 90]), 3)}; conf_median {np.round(np.percentile(c.conf_median, [10, 50, 90]), 3)}; "
      f"per-ha cells used: median {c.n_ha_with_points.median():.0f}")
