#!/usr/bin/env python3
"""
Compare peak min_distance 1 vs 2 on the labelled val/test patches, for the 5 spe500
models used by the pipeline and for their ensemble (mean of the 5 heatmaps).

Read-only use of ~/us-tree-detection-geo-share:
  * heatmaps: saved_models/<model>/evaluation_{val,test}_preds.npy, cached by
    scripts/evaluate_split.py from best.weights.h5 (the same weights the pipeline uses;
    checked against the pipeline's SHA256SUMS below);
  * labels: prepared_1m_mixed_3sd_split{k}_frac1_FINETUNE.hdf5 ({split}/gt, {split}/names);
  * scoring: utils.evaluate.evaluate (Hungarian matching within --max_distance px, default 6 m;
    the first run, results_min_distance.csv, used 10 px as evaluate_split.py), peaks via utils.segmentation.find_peaks (method "peak").
Ensemble: test only. The 137 test patches are the same in all 5 splits (checked by name),
so no model saw them in training. Val sets differ per split and each is part of the
other splits' training data, so an ensemble val score would be leaky and is not computed.

Also reports counting bias (predicted / labelled trees), overall and for the densest
quarter of patches, since the pipeline's product is a count per hectare.
Writes evaluation/results_min_distance.csv.
"""
import hashlib
import os
import sys

GEO = os.path.expanduser("~/us-tree-detection-geo-share")
HERE = os.path.dirname(os.path.abspath(__file__))
INFERENCE_DIR = os.path.join(HERE, "..", "inference")
PIPE = os.path.join(HERE, "..", "download_naip_from_pc", "pipeline")
# utils.segmentation imports the module named by --config at import time
MAXD = 6.0
for _i, _x in enumerate(sys.argv):   # --max_distance D (px = m); default 6 (the first run used 10)
    if _x == "--max_distance":
        MAXD = float(sys.argv[_i + 1])
sys.argv += ["--config", "config_ensemble_spe500"]
sys.path.insert(0, INFERENCE_DIR)   # for the config module only
sys.path.insert(0, GEO)             # utils.* from the original repo (takes precedence)

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from utils.evaluate import evaluate  # noqa: E402
from utils.segmentation import find_peaks  # noqa: E402

NAME = "log_vgg_bs12_spe500_fp0d7_att0d1_reg0_foc0d7_scl0d5_aug_unit_prepared_1m_mixed_3sd_split{}_frac1_FINETUNE_freeze0"
H5 = os.path.join(GEO, "prepared_1m_mixed_3sd_split{}_frac1_FINETUNE.hdf5")
PEAKS = [0.30, 0.35, 0.40, 0.45, 0.50]
MIN_DIST = [1, 2]


def sha256(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def check_weights():
    sums = {}
    for line in open(os.path.join(PIPE, "models", "spe500", "SHA256SUMS")):
        if line.strip():
            d, rel = line.split(None, 1)
            sums[rel.strip().lstrip("*").split("/")[0]] = d
    for k in range(1, 6):
        n = NAME.format(k)
        got = sha256(os.path.join(GEO, "saved_models", n, "best.weights.h5"))
        assert got == sums[n], f"split{k}: weights differ from the pipeline copy"
    print("Weights of all 5 models match the pipeline's frozen copies.", flush=True)


def names_of(f, split):
    for key in (f"{split}/names", f"{split}/filenames", f"{split}/image_names"):
        if key in f:
            return [x.decode() if isinstance(x, bytes) else str(x) for x in f[key][:]]
    raise KeyError(f"no names for {split}")


def score(gts, preds, md, pv):
    r = evaluate(gts=gts, preds=preds, method="peak", min_distance=md, threshold_rel=None,
                 threshold_abs=pv, max_distance=MAXD, h_value=0.2)
    n_gt = np.array([(g > 0).sum() for g in gts])
    n_pr = np.array([len(find_peaks(p, method="peak", min_distance=md, threshold_abs=pv,
                                     threshold_rel=None, h_value=0.2)[0]) for p in preds])
    dense = n_gt >= np.percentile(n_gt, 75)
    return {"precision": r["precision"], "recall": r["recall"], "f1": r["fscore"], "rmse_px": r["rmse"],
            "n_labelled": int(n_gt.sum()), "n_predicted": int(n_pr.sum()),
            "count_ratio": n_pr.sum() / max(n_gt.sum(), 1),
            "count_ratio_dense25": n_pr[dense].sum() / max(n_gt[dense].sum(), 1),
            "n_patches": len(gts)}


def main():
    check_weights()
    rows = []
    test_names, test_gts, test_preds = None, None, []
    for k in range(1, 6):
        d = os.path.join(GEO, "saved_models", NAME.format(k))
        with h5py.File(H5.format(k), "r") as f:
            for split in ("val", "test"):
                gts = f[f"{split}/gt"][:]
                preds = np.load(os.path.join(d, f"evaluation_{split}_preds.npy"))
                assert preds.shape[0] == gts.shape[0], (k, split, preds.shape, gts.shape)
                if split == "test":
                    nm = names_of(f, "test")
                    if test_names is None:
                        test_names, test_gts = nm, gts
                    else:
                        assert nm == test_names, f"split{k} test patches differ from split1's"
                        assert np.array_equal(gts, test_gts), f"split{k} test labels differ"
                    test_preds.append(preds)
                for md in MIN_DIST:
                    for pv in PEAKS:
                        rows.append({"model": f"split{k}", "set": split, "min_distance": md, "peak_value": pv,
                                     **score(gts, preds, md, pv)})
                print(f"split{k} {split}: done", flush=True)
    ens = np.mean(np.stack(test_preds), axis=0)
    for md in MIN_DIST:
        for pv in PEAKS:
            rows.append({"model": "ensemble", "set": "test", "min_distance": md, "peak_value": pv,
                         **score(test_gts, ens, md, pv)})
    print("ensemble test: done", flush=True)

    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "results_min_distance.csv" if MAXD == 10 else f"results_min_distance_{MAXD:g}m.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    fmt = {c: "{:.3f}".format for c in ["precision", "recall", "f1", "rmse_px", "count_ratio", "count_ratio_dense25"]}
    cols = ["model", "set", "min_distance", "precision", "recall", "f1", "count_ratio", "count_ratio_dense25"]
    print("\n=== peak_value 0.35 (pipeline setting) ===")
    print(df[df.peak_value == 0.35][cols].to_string(index=False, formatters=fmt))
    print("\n=== mean over the 5 single models, peak_value 0.35 ===")
    s = df[(df.peak_value == 0.35) & (df.model != "ensemble")]
    print(s.groupby(["set", "min_distance"])[["precision", "recall", "f1", "count_ratio", "count_ratio_dense25"]]
          .mean().round(3).to_string())
    print("\n=== best peak_value per min_distance (by F1) ===")
    for (m, st, md), g in df.groupby(["model", "set", "min_distance"]):
        b = g.loc[g.f1.idxmax()]
        print(f"{m:9s} {st:4s} md{md}: best peak {b.peak_value:.2f} F1 {b.f1:.3f} (F1 at 0.35: "
              f"{g[g.peak_value == 0.35].f1.iloc[0]:.3f})")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
