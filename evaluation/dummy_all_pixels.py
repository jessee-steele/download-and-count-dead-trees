#!/usr/bin/env python3
"""
Baseline: a dummy "model" that predicts a dead tree at EVERY pixel of each of the 137 test patches
(1 m pixels, test split of prepared_1m_mixed_3sd_split1_frac1_FINETUNE.hdf5).

With a prediction on every pixel, each labelled tree (gt > 0) has a prediction at distance 0, so the
one-to-one (Hungarian) matching within any radius >= 0 pairs every labelled tree:
  TP = labelled trees, FN = 0, FP = predicted points - labelled trees
(checked: labelled trees on pixels outside the prediction set would be FN; counted below).
Two variants: all 256 x 256 pixels, and only valid image pixels (images[..., 0] != 0, the area
used for trees per ha in the other evaluation scripts).
Pooled precision / recall / F1; per-patch counts and trees per ha: R^2 against the 1:1 line
(1 - SS(pred - lab) / SS(lab - mean)), OLS fit R^2, RMSE, mean bias.
Writes evaluation/dummy_all_pixels_summary.csv.
"""
import os
import h5py
import numpy as np
import pandas as pd

GEO = os.path.expanduser("~/us-tree-detection-geo-share")
HERE = os.path.dirname(os.path.abspath(__file__))
with h5py.File(os.path.join(GEO, "prepared_1m_mixed_3sd_split1_frac1_FINETUNE.hdf5"), "r") as f:
    gts, images = f["test/gt"][:], f["test/images"][:]
valid = images[..., 0] != 0
area = valid.sum(axis=(1, 2)) / 10_000
lab = (gts > 0).sum(axis=(1, 2))
rows = []
for name, pmask in (("every pixel (256 x 256)", np.ones_like(valid)), ("every valid image pixel", valid)):
    pred = pmask.sum(axis=(1, 2))
    tp = ((gts > 0) & pmask).sum(axis=(1, 2))
    fn, fp = lab - tp, pred - tp
    T = dict(tp=tp.sum(), fp=fp.sum(), fn=fn.sum())
    P, R = T["tp"] / (T["tp"] + T["fp"]), T["tp"] / (T["tp"] + T["fn"])
    rec = dict(dummy=name, patches=len(lab), labelled=int(lab.sum()), predicted=int(pred.sum()), **{k: int(v) for k, v in T.items()},
               precision=P, recall=R, f1=2 * P * R / (P + R))
    for unit, sc in (("count", np.ones(len(lab))), ("per_ha", area)):
        x, y = lab / sc, pred / sc
        rec[f"{unit}_r2_1to1"] = 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2)
        rec[f"{unit}_r2_fit"] = np.corrcoef(x, y)[0, 1] ** 2
        rec[f"{unit}_rmse"] = np.sqrt(np.mean((y - x) ** 2))
        rec[f"{unit}_mean_bias"] = np.mean(y - x)
    rows.append(rec)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "dummy_all_pixels_summary.csv"), index=False, float_format="%.6g")
pd.set_option("display.width", 250)
print(df.T.to_string())
