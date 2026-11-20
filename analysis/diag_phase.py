"""Test 2, step 2 (GPU): do AZ detections depend on the phase of the 1 m resampling grid?

Usage: python diag_phase.py sid [sid ...]
Runs the ensemble (same windows / peak finding as step 5, md1, peak 0.35) on each variant in
AZ_2023/test_resample_phase/ (p0 = pipeline grid, px03 / pxy05 / py07 = grid shifted 0.3-0.7 m,
area = anti-aliased resampling) and compares, inside the tile's own QQ cell:
  * md1 points and conf >= 0.5 points, relative to p0;
  * share of p0 points with a point within 1.5 m in the variant;
  * per 500 m block: spread of log(count ratio variant / p0) (blocks with >= 20 p0 points) -
    how much grid phase alone moves local counts.
Writes nothing but this log.
"""
import importlib
import importlib.machinery
import os
import sys

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
sids = sys.argv[1:]
sys.argv = [sys.argv[0], "--config", "config_ensemble_spe500"]
sys.path.insert(0, os.path.join(PIPE, "..", "..", "inference"))
sys.path.insert(0, PIPE)
inf = importlib.machinery.SourceFileLoader("inf05", f"{PIPE}/05_inference.py").load_module()
clip = importlib.machinery.SourceFileLoader("clip06", f"{PIPE}/06_clip_points.py").load_module()

import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from pyproj import Transformer  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

cfg = importlib.import_module("config_ensemble_spe500")
import utils.inference as ui  # noqa: E402  (mixed precision / XLA as in step 5)
from utils.geo import encode_geo  # noqa: E402

D = "/scratch/rxv7nr/naip_pc/AZ_2023/test_resample_phase"
TS, OV = 256, 32
models, _ = inf.build_models(cfg, cfg.ensemble_models, cfg.saved_model_directory, TS + 2 * OV)
fns = [ui.make_predict_fn(m) for m in models]


def heatmap(img, tr, crs):
    H, W = img.shape[:2]
    P = TS + 2 * OV
    to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
    conf = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.uint8)
    for r in ui._tile_starts(H, TS, TS):
        for c in ui._tile_starts(W, TS, TS):
            r0, r1, c0, c1 = max(0, r - OV), min(H, r + TS + OV), max(0, c - OV), min(W, c + TS + OV)
            t = img[r0:r1, c0:c1][None].astype(np.float32)
            t = np.pad(t, ((0, 0), (0, P - t.shape[1]), (0, P - t.shape[2]), (0, 0)))
            rc, cc = r + min(TS, H - r) // 2, c + min(TS, W - c) // 2
            lon, lat = to_ll.transform(*(tr * (cc + 0.5, rc + 0.5)))   # as run_tiled_inference (xy() = centre)
            g = encode_geo(lat, lon, mode="unit").astype("float32")[None]
            p = sum(fn([t, g]) for fn in fns) / len(fns)
            top, left = (OV if r > 0 else 0), (OV if c > 0 else 0)
            bot, right = (OV if r + TS < H else 0), (OV if c + TS < W else 0)
            p = p.numpy()[0, top:p.shape[1] - bot, left:p.shape[2] - right, 0]
            h, w = min(H - r, p.shape[0]), min(W - c, p.shape[1])
            conf[r:r + h, c:c + w] += p[:h, :w]
            cnt[r:r + h, c:c + w] += 1
    return conf / np.maximum(cnt, 1)


for sid in sids:
    w, s, e, n = clip.qq_cell(sid)
    res = {}
    for v in ["p0", "px03", "pxy05", "py07", "area"]:
        with rasterio.open(f"{D}/{sid}__{v}.tif") as src:
            img = src.read().transpose(1, 2, 0)
            tr, crs = src.transform, src.crs
        h = heatmap(img, tr, crs)
        idx, val = ui._tiled_peak_finding(conf_map=h, input_size=256, overlap=32, min_distance=1,
                                          threshold_abs=cfg.peak_value, threshold_rel=None, method=cfg.peak_method)
        idx, k = np.unique(idx, axis=0, return_index=True)
        val = val[k]
        x, y = tr * (idx[:, 1] + 0.5, idx[:, 0] + 0.5)
        lon, lat = Transformer.from_crs(crs, 4269, always_xy=True).transform(x, y)
        inside = (lon >= w) & (lon < e) & (lat >= s) & (lat < n)
        res[v] = (np.c_[x, y][inside], val[inside])
        print(f"  {sid} {v}: {inside.sum()} md1 points in the QQ cell", flush=True)
    P0, c0 = res["p0"]
    tree = cKDTree(P0)
    bx0, by0 = P0.min(0)
    blk = lambda P: (((P[:, 0] - bx0) // 500).astype(int) * 1000 + ((P[:, 1] - by0) // 500).astype(int))
    b0 = blk(P0)
    keys, n0 = np.unique(b0, return_counts=True)
    good = n0 >= 20
    print(f"\n== {sid}: inside its QQ cell; p0 = pipeline tile ({len(P0)} points, {(c0 >= 0.5).sum()} with conf>=0.5); "
          f"{good.sum()} blocks of 500 m with >= 20 points")
    print(f"   {'variant':8s} {'points':>7s} {'vs p0':>6s} {'conf>=.5 vs p0':>14s} {'p0 pts matched <=1.5m':>21s} "
          f"{'500 m blocks: sd log ratio':>27s} {'10-90% block ratio':>19s}")
    for v, (P, cv) in res.items():
        m = np.mean(cKDTree(P).query(P0, distance_upper_bound=1.5)[0] <= 1.5)
        bv = blk(P)
        nv = np.array([np.sum(bv == k) for k in keys])
        lr = np.log(np.maximum(nv[good], 1) / n0[good])
        print(f"   {v:8s} {len(P):7d} {len(P) / len(P0):6.3f} {(cv >= .5).sum() / max((c0 >= .5).sum(), 1):14.3f} "
              f"{m:21.3f} {lr.std():27.3f} {np.exp(np.percentile(lr, 10)):9.2f}-{np.exp(np.percentile(lr, 90)):.2f}")
