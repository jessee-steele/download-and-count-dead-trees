"""Centre-to-edge test: within each tile's own QQ cell, are detections (and shadow share)
higher toward the edges than at the centre? Each tile is normalised by its own mean, so
differences in forest between tiles cancel and no cross-tile selection effect enters.

Usage: python centre_edge.py ST_YEAR [n_point_tiles] [n_image_tiles]
Points: md1 clipped points of random tiles (>= 100 points). Image: 10 m blocks of random tiles.
Reports (equal weight per tile; mean and median of the tile-normalised values):
  * 5 x 5 grid over the cell (north at top);
  * profile by distance to the nearest cell edge (m);
  * profile by distance to the nearest W/E edge and to the nearest S/N edge separately;
  * per tile, edge/centre ratio (outer 500 m vs the rest) for points and for shadow share,
    and their correlation across tiles (image tiles that also have points).
"""
import importlib.machinery
import os
import sys

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
clip = importlib.machinery.SourceFileLoader("clip", f"{PIPE}/06_clip_points.py").load_module()
R = "/scratch/rxv7nr/naip_pc"
sy = sys.argv[1]
n_pt = int(sys.argv[2]) if len(sys.argv) > 2 else 800
n_im = int(sys.argv[3]) if len(sys.argv) > 3 else 100
M = 111_320.0
DB = np.array([0, 100, 250, 500, 1000, 1500, 2000, 4000])
rng = np.random.default_rng(7)
d_clip = f"{R}/{sy}/inference/points_clipped"
sids = sorted(f[:-5] for f in os.listdir(d_clip) if f.endswith(".gpkg"))


def geom(sid, lon, lat):
    w, s, e, n = clip.qq_cell(sid)
    kx = M * np.cos(np.radians((s + n) / 2))
    W, H = (e - w) * kx, (n - s) * M
    x, y = (lon - w) * kx, (lat - s) * M
    return x, y, W, H


def band_area(W, H, ddx=None, ddy=None):
    """Area of {nearest-edge distance in [a, b)} in a W x H rectangle, for the DB bins."""
    f = lambda t: max(W - 2 * t, 0) * max(H - 2 * t, 0)
    return np.array([f(a) - f(b) for a, b in zip(DB[:-1], DB[1:])])


def profiles(x, y, W, H, wts=None, area_wts=None):
    """Tile-normalised: grid 5x5, nearest-edge bins, W/E-edge bins, S/N-edge bins.
    For points: wts None (counts) and densities by area. For image blocks: means of wts."""
    gx = np.clip((x / W * 5).astype(int), 0, 4)
    gy = np.clip((y / H * 5).astype(int), 0, 4)
    d = np.minimum.reduce([x, W - x, y, H - y])
    dwe = np.minimum(x, W - x)
    dsn = np.minimum(y, H - y)
    out = {}
    if wts is None:   # point densities
        tot = len(x) / (W * H)
        g = np.zeros((5, 5))
        np.add.at(g, (4 - gy, gx), 1)
        out["grid"] = g / (W * H / 25) / tot
        out["edge"] = np.histogram(d, DB)[0] / np.maximum(band_area(W, H), 1) / tot
        E1 = np.array([0, 100, 250, 500, 1000, 1500, 2000, 3500])
        a_we = np.diff(np.minimum(E1, W / 2)) * 2 * H
        a_sn = np.diff(np.minimum(E1, H / 2)) * 2 * W
        out["we"] = np.histogram(dwe, E1)[0] / np.maximum(a_we, 1) / tot
        out["sn"] = np.histogram(dsn, E1)[0] / np.maximum(a_sn, 1) / tot
        out["ratio"] = (np.sum(d < 500) / band_area(W, H)[:3].sum()) / (np.sum(d >= 500) / band_area(W, H)[3:].sum())
    else:
        mu = wts.mean()
        def mean_by(k, nb):
            s = np.bincount(k, wts, nb)
            c = np.bincount(k, minlength=nb)
            return np.where(c > 0, s / np.maximum(c, 1), np.nan) / mu
        out["grid"] = mean_by((4 - gy) * 5 + gx, 25).reshape(5, 5)
        out["edge"] = mean_by(np.clip(np.digitize(d, DB) - 1, 0, len(DB) - 2), len(DB) - 1)
        E1 = np.array([0, 100, 250, 500, 1000, 1500, 2000, 3500])
        out["we"] = mean_by(np.clip(np.digitize(dwe, E1) - 1, 0, 6), 7)
        out["sn"] = mean_by(np.clip(np.digitize(dsn, E1) - 1, 0, 6), 7)
        out["ratio"] = wts[d < 500].mean() / wts[d >= 500].mean()
    return out


def report(name, P):
    print(f"\n   {name}: {len(P)} tiles (tile-normalised; 1.00 = tile mean)")
    G = np.stack([p["grid"] for p in P])
    print("     5 x 5 grid over the cell, north at top (mean | median):")
    for i in range(5):
        print("       " + " ".join(f"{v:4.2f}" for v in np.nanmean(G, 0)[i]) + "   |   "
              + " ".join(f"{v:4.2f}" for v in np.nanmedian(G, 0)[i]))
    lab = " ".join(f"{a}-{b}" for a, b in zip(DB[:-1], DB[1:]))
    E = np.stack([p["edge"] for p in P])
    print(f"     by distance to nearest edge ({lab} m): mean " + " ".join(f"{v:4.2f}" for v in np.nanmean(E, 0))
          + " | median " + " ".join(f"{v:4.2f}" for v in np.nanmedian(E, 0)))
    for k, t in (("we", "nearest W/E edge"), ("sn", "nearest S/N edge")):
        X = np.stack([p[k] for p in P])
        print(f"     by distance to {t} (0-100 ... 2000-3500 m): mean " + " ".join(f"{v:4.2f}" for v in np.nanmean(X, 0))
              + " | median " + " ".join(f"{v:4.2f}" for v in np.nanmedian(X, 0)))
    r = np.array([p["ratio"] for p in P])
    r = r[np.isfinite(r) & (r > 0)]
    print(f"     per tile, outer 500 m / rest: median {np.median(r):.3f}, mean of log -> x{np.exp(np.mean(np.log(r))):.3f}, "
          f"10-90% {np.percentile(r, 10):.2f}-{np.percentile(r, 90):.2f}, share > 1: {np.mean(r > 1):.2f}")
    return r


print(f"== {sy}")
# ---------- points ----------
PP, pratio = [], {}
for sid in rng.choice(sids, size=min(n_pt, len(sids)), replace=False):
    g = gpd.read_file(f"{d_clip}/{sid}.gpkg")
    if "md1" in g.columns:
        g = g[g.md1 == 1]
    if len(g) < 100:
        continue
    ll = g.to_crs(4269)
    x, y, W, H = geom(sid, ll.geometry.x.to_numpy(), ll.geometry.y.to_numpy())
    p = profiles(x, y, W, H)
    PP.append(p)
    pratio[sid] = p["ratio"]
report("md1 points", PP)

# ---------- image ----------
B = 10
IM = {k: [] for k in ["dark", "texture", "bright", "N"]}
iratio = {}
im_sids = list(pratio)[:n_im]
for sid in im_sids:
    with rasterio.open(f"{R}/{sy}/tiles/{sid}.tif") as src:
        xx = src.read().astype(np.float32)
        tr, crs = src.transform, src.crs
    valid = np.all(xx > 0, axis=0)
    br = xx[:3].mean(0)
    gy_, gx_ = np.gradient(br)
    p10 = np.percentile(br[valid], 10)
    Hh, Ww = br.shape
    H2, W2 = Hh // B * B, Ww // B * B
    blk = lambda a: a[:H2, :W2].reshape(H2 // B, B, W2 // B, B).mean((1, 3))
    v = blk(valid.astype(np.float32)) == 1
    fields = {"dark": blk((br < p10).astype(np.float32)), "texture": blk(np.hypot(gx_, gy_)),
              "bright": blk(br), "N": blk(xx[3])}
    rr, cc = np.mgrid[0:H2 // B, 0:W2 // B]
    X, Y = tr * (cc * B + B / 2, rr * B + B / 2)
    lon, lat = Transformer.from_crs(crs, 4269, always_xy=True).transform(X, Y)
    x, y, W, H = geom(sid, lon, lat)
    ins = v & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    for k, f in fields.items():
        p = profiles(x[ins], y[ins], W, H, wts=f[ins])
        IM[k].append(p)
        if k == "dark":
            iratio[sid] = p["ratio"]
for k in IM:
    report(f"image {k}", IM[k])
common = [s for s in iratio if s in pratio]
a = np.log([pratio[s] for s in common])
b = np.log([iratio[s] for s in common])
ok = np.isfinite(a) & np.isfinite(b)
print(f"\n   across {ok.sum()} tiles: corr(log edge/centre ratio of points, of shadow share) = {np.corrcoef(a[ok], b[ok])[0, 1]:+.2f}")
