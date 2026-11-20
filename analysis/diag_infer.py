"""Is the excess of detections toward a tile's west/east sides caused by processing (where
ground sits in the image / inference windows / peak-finding tiles) or by the image content?

Usage: python diag_infer.py ST_YEAR sid [sid ...]       (GPU; same models/config as step 5)

Each tile is run several times; every run is mapped back to the original pixel grid:
  base      the tile as is (same windows as the pipeline; reproduces the pipeline points)
  shift128  first 128 rows and 128 cols dropped -> every window and peak tile moves by half
  shift64x  first 64 cols dropped (window grid moved 64 px east)
  flipLR    image mirrored left-right (ground near the west edge is now processed at the east
            edge of the image, and vice versa); heatmap mirrored back
  flipUD    image mirrored top-bottom
The geo input (lat/lon unit vector of the window centre) always uses the true location.
Compared over a common area (the image minus a 300 px margin):
  * total md1 points and heatmap mean per run;
  * profile across the tile's QQ cell, west -> east (10 bins, points per run relative to its
    own mean) -> if the edge excess stays with the ground in every run, it is in the imagery;
    if it moves with image position (e.g. swaps sides under flipLR), it is processing;
  * agreement with base: share of base points with a point within 2 px;
  * base heatmap / points by position inside the 256 px window (8 x 8 bins of 32 px):
    window-position bias.
"""
import importlib.machinery
import os
import sys
import time

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
sys.argv = [sys.argv[0], "--config", "config_ensemble_spe500"] + sys.argv[1:]
sys.path.insert(0, os.path.join(PIPE, "..", "..", "inference"))
sys.path.insert(0, PIPE)
inf = importlib.machinery.SourceFileLoader("inf05", f"{PIPE}/05_inference.py").load_module()
clip = importlib.machinery.SourceFileLoader("clip06", f"{PIPE}/06_clip_points.py").load_module()

import importlib  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
import tensorflow as tf  # noqa: E402
from pyproj import Transformer  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

cfg = importlib.import_module("config_ensemble_spe500")
import utils.inference as ui  # noqa: E402  (sets mixed precision / XLA as in step 5; before building models)
from utils.geo import encode_geo  # noqa: E402

args = sys.argv[3:]
sy, sids = args[0], args[1:]
R = "/scratch/rxv7nr/naip_pc"
TS, OV = 256, 32
models, _ = inf.build_models(cfg, cfg.ensemble_models, cfg.saved_model_directory, TS + 2 * OV)
fns = [ui.make_predict_fn(m) for m in models]
print(f"{len(models)} models; GPUs {tf.config.list_physical_devices('GPU')}", flush=True)


def heatmap(img, geo_of):
    """Same window logic as utils.inference.run_tiled_inference, on an in-memory array (H, W, 4).
    geo_of(row, col) -> (lon, lat) of a pixel of img."""
    H, W = img.shape[:2]
    P = TS + 2 * OV
    conf = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.uint8)
    for r in ui._tile_starts(H, TS, TS):
        for c in ui._tile_starts(W, TS, TS):
            r0, r1, c0, c1 = max(0, r - OV), min(H, r + TS + OV), max(0, c - OV), min(W, c + TS + OV)
            t = img[r0:r1, c0:c1][None].astype(np.float32)
            t = np.pad(t, ((0, 0), (0, P - t.shape[1]), (0, P - t.shape[2]), (0, 0)))
            lon, lat = geo_of(r + min(TS, H - r) // 2, c + min(TS, W - c) // 2)
            g = encode_geo(lat, lon, mode="unit").astype("float32")[None]
            p = sum(fn([t, g]) for fn in fns) / len(fns)
            top, left = (OV if r > 0 else 0), (OV if c > 0 else 0)
            bot, right = (OV if r + TS < H else 0), (OV if c + TS < W else 0)
            p = p.numpy()[0, top:p.shape[1] - bot, left:p.shape[2] - right, 0]
            h, w = min(H - r, p.shape[0]), min(W - c, p.shape[1])
            conf[r:r + h, c:c + w] += p[:h, :w]
            cnt[r:r + h, c:c + w] += 1
    return conf / np.maximum(cnt, 1)


def peaks(conf):
    idx, _ = ui._tiled_peak_finding(conf_map=conf, input_size=256, overlap=32, min_distance=1,
                                    threshold_abs=cfg.peak_value, threshold_rel=None, method=cfg.peak_method)
    return np.unique(idx, axis=0)


for sid in sids:
    with rasterio.open(f"{R}/{sy}/tiles/{sid}.tif") as src:
        img = src.read().transpose(1, 2, 0)
        tr, crs = src.transform, src.crs
    H, W = img.shape[:2]
    to_ll = Transformer.from_crs(crs, 4326, always_xy=True)

    def ll(r, c):
        return to_ll.transform(*(tr * (c + 0.5, r + 0.5)))

    runs = {}
    t0 = time.time()
    # each: (image to process, geo_of for that image, function mapping heatmap back to original grid,
    #        function mapping peak (row, col) back)
    variants = {
        "base": (img, ll, lambda h: h, lambda p: p),
        "shift128": (img[128:, 128:], lambda r, c: ll(r + 128, c + 128),
                     lambda h: np.pad(h, ((128, 0), (128, 0)), constant_values=np.nan), lambda p: p + [128, 128]),
        "shift64x": (img[:, 64:], lambda r, c: ll(r, c + 64),
                     lambda h: np.pad(h, ((0, 0), (64, 0)), constant_values=np.nan), lambda p: p + [0, 64]),
        "flipLR": (img[:, ::-1], lambda r, c: ll(r, W - 1 - c), lambda h: h[:, ::-1],
                   lambda p: np.c_[p[:, 0], W - 1 - p[:, 1]]),
        "flipUD": (img[::-1], lambda r, c: ll(H - 1 - r, c), lambda h: h[::-1],
                   lambda p: np.c_[H - 1 - p[:, 0], p[:, 1]]),
    }
    for name, (im, geo, back_h, back_p) in variants.items():
        t1 = time.time()
        h = heatmap(np.ascontiguousarray(im), geo)
        pk = back_p(peaks(h).astype(np.int64))
        runs[name] = (back_h(h), pk)
        print(f"  {sid} {name}: {len(pk)} md1 points, {time.time() - t1:.0f}s", flush=True)

    # common area and QQ-cell position of every pixel column/row (x across the cell)
    m = 300
    w, s, e, n = clip.qq_cell(sid)
    to_cell = Transformer.from_crs(crs, 4269, always_xy=True)

    def fx_of(p):
        x, y = tr * (p[:, 1] + 0.5, p[:, 0] + 0.5)
        lon, lat = to_cell.transform(x, y)
        return (lon - w) / (e - w), (lat - s) / (n - s)

    def common(p):
        return p[(p[:, 0] >= m) & (p[:, 0] < H - m) & (p[:, 1] >= m) & (p[:, 1] < W - m)]

    valid = np.all(img > 0, axis=2)
    pipe = None
    try:
        import geopandas as gpd
        g = gpd.read_file(f"{R}/{sy}/inference/points/{sid}.gpkg")
        g = g[g.md1 == 1] if "md1" in g.columns else g
        c_, r_ = ~tr * (g.geometry.x.to_numpy(), g.geometry.y.to_numpy())
        pipe = len(np.unique(np.c_[np.floor(r_), np.floor(c_)].astype(int), axis=0))
    except Exception as ex:
        print(f"  (pipeline points not read: {ex})")
    print(f"\n== {sid}: {H}x{W} px; pipeline md1 points {pipe}, base rerun {len(runs['base'][1])}; "
          f"{time.time() - t0:.0f}s")
    bp = common(runs["base"][1])
    tree = cKDTree(bp)
    hb = runs["base"][0][m:H - m, m:W - m]
    vb = valid[m:H - m, m:W - m]
    print(f"   {'run':9s} {'points':>7s} {'vs base':>8s} {'heat mean':>9s} {'base pts matched <=2px':>22s}   "
          f"QQ-cell profile W->E (10 bins, rel. to mean; inside the cell)")
    for name, (h, pk) in runs.items():
        cp = common(pk)
        hh = h[m:H - m, m:W - m]
        ok = vb & np.isfinite(hh)
        matched = np.mean(cKDTree(cp).query(bp, distance_upper_bound=2)[0] <= 2) if len(cp) else 0
        fx, fy = fx_of(cp)
        inside = (fx >= 0) & (fx < 1) & (fy >= 0) & (fy < 1)
        hist = np.histogram(fx[inside], 10, (0, 1))[0].astype(float)
        print(f"   {name:9s} {len(cp):7d} {len(cp) / len(bp):8.3f} {np.nanmean(hh[ok]):9.4f} {matched:22.3f}   "
              + " ".join(f"{v:4.2f}" for v in hist / hist.mean()))
    # window-position bias in base: position of each pixel inside its 256 px window core
    rr, cc = np.mgrid[0:H, 0:W]
    hbase = runs["base"][0]
    wpos = (rr % TS) // 32 * 8 + (cc % TS) // 32
    sel = valid.copy()
    sel[:m] = sel[-m:] = False
    sel[:, :m] = sel[:, -m:] = False
    hm = np.bincount(wpos[sel], hbase[sel], 64) / np.bincount(wpos[sel], minlength=64)
    pbp = runs["base"][1]
    pbp = common(pbp)
    pcnt = np.bincount(((pbp[:, 0] % TS) // 32 * 8 + (pbp[:, 1] % TS) // 32), minlength=64)
    pcnt = pcnt / pcnt.mean()
    print("   base: heatmap mean / point density by position inside the 256 px window (rows: 32 px bands "
          "top->bottom; cols left->right), rel. to mean")
    for i in range(8):
        print("     " + " ".join(f"{v:4.2f}" for v in hm[i * 8:(i + 1) * 8] / hm.mean()) + "   |   "
              + " ".join(f"{v:4.2f}" for v in pcnt[i * 8:(i + 1) * 8]))
