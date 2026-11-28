#!/usr/bin/env python3
"""
Test-set metrics of ONE saved model on the 137 test patches used for the ensemble evaluation
(test split of prepared_1m_mixed_3sd_split1_frac1_FINETUNE.hdf5; identical in all 5 splits),
scored exactly like per_patch_ensemble.py / count_r2.py:
  peaks: utils.segmentation.find_peaks, method "peak", --min_distance (1), --peak_value (0.35);
  labelled trees = gt > 0; Hungarian matching (utils.evaluate.find_matching) within --max_distance
  px (default 6 = 6 m on the 1 m patches);
  pooled precision / recall / F1 over all patches;
  counts per patch and trees per ha (valid 1 m pixels): OLS slope/intercept, R^2 of the fit,
  R^2 against the 1:1 line (1 - SS(pred - lab) / SS(lab - mean)), RMSE, mean bias.

Prediction (GPU): the model is built as scripts/test.py of ~/us-tree-detection-geo-share builds it
(SFANet, RGBN preprocessing from the HDF5 attrs, geo_mode "unit" FiLM with test/geo_unit), and
<saved_models>/<model>/best.weights.h5 is loaded. Heatmaps are cached in
evaluation/preds_<model>.npy (--rescore reuses them). Read-only use of the geo-share repo.

Subsets reported: all 137 patches; patches from NAIP years >= --unseen_from (2018): a model
trained only on 2010-2017 imagery (the BASE models) cannot have seen them; and <= 2017.
For comparison the same metrics are printed for the 5-model fine-tuned ensemble (md1 pipeline
setting) and the split-1 fine-tuned model from their cached heatmaps.
Writes evaluation/eval_<model>_per_patch_<D>m.csv and eval_<model>_summary_<D>m.csv (D = max_distance).
"""
import argparse
import os
import re
import sys

GEO = os.path.expanduser("~/us-tree-detection-geo-share")
HERE = os.path.dirname(os.path.abspath(__file__))
FT = "log_vgg_bs12_spe500_fp0d7_att0d1_reg0_foc0d7_scl0d5_aug_unit_prepared_1m_mixed_3sd_split{}_frac1_FINETUNE_freeze0"


def predict(model_dir, images, geos, bands):
    import importlib.util
    sys.path.insert(0, GEO)
    from models import SFANet
    import utils.preprocess as pp
    spec_cfg = [f for f in os.listdir(model_dir) if f.startswith(("config", "job_config")) and f.endswith(".py")]
    geo_mode, film_hidden, film_dropout = "unit", 64, 0.1
    if spec_cfg:   # read the few architecture settings from the model's own saved config
        txt = open(os.path.join(model_dir, spec_cfg[0])).read()
        for k in ("model", "geo_mode", "bands", "backbone"):
            m = re.search(rf"^{k}\s*=\s*(.+?)(#.*)?$", txt, re.M)
            print(f"  saved config {k} = {m.group(1).strip() if m else '?'}", flush=True)
    preprocess = getattr(pp, f"preprocess_{bands}")
    train_model, model = SFANet.build_model(images.shape[1:], preprocess_fn=preprocess, geo_mode=geo_mode, geo_dim=3,
                                            film_hidden=film_hidden, film_dropout=film_dropout, backbone=None,
                                            encoder_weights=None)
    train_model.load_weights(os.path.join(model_dir, "best.weights.h5"))
    return model.predict([images, geos], verbose=2, batch_size=1)[..., 0]


def stats(x, y):
    b, a = np.polyfit(x, y, 1)
    return {"slope": b, "intercept": a, "r2_fit": np.corrcoef(x, y)[0, 1] ** 2,
            "r2_1to1": 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2),
            "rmse": np.sqrt(np.mean((y - x) ** 2)), "mean_bias": np.mean(y - x)}


def score(preds, gts, names, area, md, pv, maxd):
    from utils.evaluate import find_matching
    from utils.segmentation import find_peaks
    rows = []
    for name, gt, pred, ar in zip(names, gts, preds, area):
        gr, gc = np.where(gt > 0)
        gt_idx = np.stack([gr, gc], axis=-1)
        pr_idx, _ = find_peaks(pred, method="peak", min_distance=md, threshold_abs=pv, threshold_rel=None, h_value=0.2)
        tp, fp, fn, _ = find_matching(gt_idx, pr_idx, maxd)
        m = re.match(r"image_\d+_([A-Z]{2})_(\d{4})", name)
        rows.append(dict(patch=name, state=m.group(1) if m else "", year=int(m.group(2)) if m else -1, area_ha=ar,
                         actual_trees=len(gt_idx), predicted_trees=len(pr_idx), tp=tp, fp=fp, fn=fn))
    return pd.DataFrame(rows)


def summary(df, label, subset):
    T = df[["tp", "fp", "fn"]].sum()
    P, R = T.tp / (T.tp + T.fp), T.tp / (T.tp + T.fn)
    out = dict(model=label, subset=subset, patches=len(df), labelled=int(df.actual_trees.sum()),
               predicted=int(df.predicted_trees.sum()), tp=int(T.tp), fp=int(T.fp), fn=int(T.fn),
               precision=P, recall=R, f1=2 * P * R / (P + R))
    for unit, sc in (("count", np.ones(len(df))), ("per_ha", df.area_ha.to_numpy())):
        for k, v in stats(df.actual_trees.to_numpy() / sc, df.predicted_trees.to_numpy() / sc).items():
            out[f"{unit}_{k}"] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Folder name under ~/us-tree-detection-geo-share/saved_models")
    ap.add_argument("--min_distance", type=int, default=1)
    ap.add_argument("--peak_value", type=float, default=0.35)
    ap.add_argument("--unseen_from", type=int, default=2018)
    ap.add_argument("--max_distance", type=float, default=6, help="Matching distance in px (= m)")
    ap.add_argument("--rescore", action="store_true", help="Reuse the cached heatmaps")
    a = ap.parse_args()
    # utils.segmentation imports the config module named by --config at import time (as in
    # per_patch_ensemble.py); peak settings are passed explicitly, so the config only satisfies the import
    sys.argv += ["--config", "config_ensemble_spe500"]
    sys.path.insert(0, os.path.join(HERE, "..", "inference"))
    sys.path.insert(0, GEO)
    import h5py
    with h5py.File(os.path.join(GEO, "prepared_1m_mixed_3sd_split1_frac1_FINETUNE.hdf5"), "r") as f:
        images, gts = f["test/images"][:], f["test/gt"][:]
        geos = f["test/geo_unit"][:]
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["test/names"][:]]
        bands = f.attrs["bands"]
        bands = bands.decode() if isinstance(bands, bytes) else str(bands)
    area = np.count_nonzero(images[..., 0], axis=(1, 2)) / 10_000
    cache = os.path.join(HERE, f"preds_{a.model}.npy")
    if a.rescore and os.path.exists(cache):
        preds = np.load(cache)
    else:
        print(f"predicting {len(images)} test patches ({bands}) with {a.model}", flush=True)
        preds = predict(os.path.join(GEO, "saved_models", a.model), images, geos, bands)
        np.save(cache, preds.astype(np.float32))
    print(f"heatmaps {preds.shape}, max {preds.max():.3f}", flush=True)

    runs = {a.model: preds,
            "fine-tuned split1 model": np.load(os.path.join(GEO, "saved_models", FT.format(1), "evaluation_test_preds.npy")),
            "fine-tuned 5-model ensemble (pipeline)": np.mean(np.stack(
                [np.load(os.path.join(GEO, "saved_models", FT.format(k), "evaluation_test_preds.npy")) for k in range(1, 6)]),
                axis=0)}
    rows = []
    for label, p in runs.items():
        df = score(p, gts, names, area, a.min_distance, a.peak_value, a.max_distance)
        if label == a.model:
            df.to_csv(os.path.join(HERE, f"eval_{a.model}_per_patch_{a.max_distance:g}m.csv"), index=False, float_format="%.4f")
        rows.append(summary(df, label, "all"))
        rows.append(summary(df[df.year >= a.unseen_from], label, f"NAIP year >= {a.unseen_from}"))
        rows.append(summary(df[df.year < a.unseen_from], label, f"NAIP year < {a.unseen_from}"))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, f"eval_{a.model}_summary_{a.max_distance:g}m.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(f"\npeak {a.peak_value}, min_distance {a.min_distance}, match <= {a.max_distance:g} m")
    cols = ["model", "subset", "patches", "labelled", "predicted", "precision", "recall", "f1", "count_r2_1to1",
            "count_r2_fit", "count_slope", "count_rmse", "count_mean_bias", "per_ha_r2_1to1", "per_ha_rmse"]
    print(out[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

if __name__ == "__main__":
    main()
