"""Are detections more abundant toward the west/east sides of each tile, and is that in the
imagery or in the processing?

Usage: python diag_edges.py ST_YEAR [n_point_tiles] [n_image_tiles]

1. Point profile: md1 clipped points of a random sample of tiles, by position across the
   tile's own QQ cell (fx: 0 = west edge, 1 = east edge; fy: 0 = south, 1 = north), 20 bins,
   relative to the mean. Also raw points by raster column / row fraction.
2. Image profile: for a sample of tiles, image properties over the QQ cell in the same fx/fy
   bins: brightness, NIR, NDVI, texture (mean |gradient| of brightness, 1 m), dark-pixel share
   (shadows: brightness below the tile's 10th percentile). If an image property follows the
   same U-shape as the points, the excess is in the imagery (e.g. view angle across the
   flight line), not the processing.
3. Pixel identity in the overlap of neighbour pairs (seam_pairs_<ST_YEAR>.csv, the pairs with
   the largest count steps, plus any pairs given in EXTRA): tile B resampled (nearest) onto
   tile A's 1 m grid over the +-150 m strip around the shared edge; per-pixel correlation and
   mean |difference| of brightness, raw and after 5x5 smoothing (which removes the effect of a
   sub-pixel grid shift). ~1.0 = same source image; clearly lower = different photos.
"""
import importlib.machinery
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
clip = importlib.machinery.SourceFileLoader("clip", f"{PIPE}/06_clip_points.py").load_module()
R = "/scratch/rxv7nr/naip_pc"
A = "/home/rxv7nr/download-and-count-dead-trees/analysis"
sy = sys.argv[1]
n_pt = int(sys.argv[2]) if len(sys.argv) > 2 else 600
n_im = int(sys.argv[3]) if len(sys.argv) > 3 else 60
EXTRA = {"AZ_2023": [("EW", "m_3411103_se_12_030_20230615_20240328", "m_3411104_sw_12_030_20230615_20240328")]}
NB = 20
rng = np.random.default_rng(3)
d_clip, d_raw = f"{R}/{sy}/inference/points_clipped", f"{R}/{sy}/inference/points"
sids = sorted(f[:-5] for f in os.listdir(d_clip) if f.endswith(".gpkg"))
fmt = lambda v: " ".join(f"{x:4.2f}" for x in v)

# ---------- 1. point profiles ----------
hx, hy, rx, ry = (np.zeros(NB) for _ in range(4))
per_tile = []
for sid in rng.choice(sids, size=min(n_pt, len(sids)), replace=False):
    w, s, e, n = clip.qq_cell(sid)
    g = gpd.read_file(f"{d_clip}/{sid}.gpkg")
    if "md1" in g.columns:
        g = g[g.md1 == 1]
    if len(g) < 50:
        continue
    ll = g.to_crs(4269)
    fx = (ll.geometry.x.to_numpy() - w) / (e - w)
    fy = (ll.geometry.y.to_numpy() - s) / (n - s)
    cx = np.histogram(fx, NB, (0, 1))[0]
    hx += cx
    hy += np.histogram(fy, NB, (0, 1))[0]
    per_tile.append((sid, len(g), cx[[0, 1, 2, -3, -2, -1]].sum() / max(cx[7:13].sum(), 1) * 6 / 6))
    gr = gpd.read_file(f"{d_raw}/{sid}.gpkg")
    if "md1" in gr.columns:
        gr = gr[gr.md1 == 1]
    with rasterio.open(f"{R}/{sy}/tiles/{sid}.tif") as src:
        inv = ~src.transform
        W, H = src.width, src.height
    c, r = inv * (gr.geometry.x.to_numpy(), gr.geometry.y.to_numpy())
    rx += np.histogram(c / W, NB, (0, 1))[0]
    ry += np.histogram(r / H, NB, (0, 1))[0]
print(f"== 1. {sy}: md1 points of {len(per_tile)} random tiles, density by position (mean = 1.00)")
print(f"   across the QQ cell, west -> east : {fmt(hx / hx.mean())}")
print(f"   across the QQ cell, south -> north: {fmt(hy / hy.mean())}")
print(f"   raw points by raster column (whole image incl. overlap), left -> right: {fmt(rx / rx.mean())}")
print(f"   raw points by raster row, top -> bottom: {fmt(ry / ry.mean())}")
pt = pd.DataFrame(per_tile, columns=["sid", "n", "edge_vs_centre"])
print(f"   per tile, density in outer 15% (W+E) / central 30%: median {pt.edge_vs_centre.median():.2f}, "
      f"10-90% {pt.edge_vs_centre.quantile(.1):.2f}-{pt.edge_vs_centre.quantile(.9):.2f}; "
      f"share of tiles > 1.2: {(pt.edge_vs_centre > 1.2).mean():.2f}")
pt.sort_values("edge_vs_centre").to_csv(f"{A}/diag_edges_tiles_{sy}.csv", index=False)

# ---------- 2. image profiles ----------
props = ["bright", "N", "ndvi", "texture", "dark"]
acc = {(k, ax): np.zeros(NB) for k in props for ax in "xy"}
cnt = {ax: np.zeros(NB) for ax in "xy"}
B = 10   # block size (px) for aggregation
for sid in rng.choice(sids, size=min(n_im, len(sids)), replace=False):
    w, s, e, n = clip.qq_cell(sid)
    with rasterio.open(f"{R}/{sy}/tiles/{sid}.tif") as src:
        x = src.read().astype(np.float32)
        tr, crs = src.transform, src.crs
    valid = np.all(x > 0, axis=0)
    br = x[:3].mean(0)
    gy, gx = np.gradient(br)
    grad = np.hypot(gx, gy)
    p10 = np.percentile(br[valid], 10)
    ndvi = (x[3] - x[0]) / np.maximum(x[3] + x[0], 1)
    H, W = br.shape
    H2, W2 = H // B * B, W // B * B

    def blk(a):
        return a[:H2, :W2].reshape(H2 // B, B, W2 // B, B).mean((1, 3))
    v = blk(valid.astype(np.float32)) == 1
    fields = {"bright": blk(br), "N": blk(x[3]), "ndvi": blk(ndvi), "texture": blk(grad),
              "dark": blk((br < p10).astype(np.float32))}
    rr, cc = np.mgrid[0:H2 // B, 0:W2 // B]
    X, Y = tr * (cc * B + B / 2, rr * B + B / 2)
    lon, lat = Transformer.from_crs(crs, 4269, always_xy=True).transform(X, Y)
    fx, fy = (lon - w) / (e - w), (lat - s) / (n - s)
    inside = v & (fx >= 0) & (fx < 1) & (fy >= 0) & (fy < 1)
    bx = np.clip((fx * NB).astype(int), 0, NB - 1)[inside]
    by = np.clip((fy * NB).astype(int), 0, NB - 1)[inside]
    cnt["x"] += np.bincount(bx, minlength=NB)
    cnt["y"] += np.bincount(by, minlength=NB)
    for k, f in fields.items():
        acc[(k, "x")] += np.bincount(bx, f[inside], minlength=NB)
        acc[(k, "y")] += np.bincount(by, f[inside], minlength=NB)
print(f"\n== 2. {sy}: image properties across the QQ cell ({n_im} random tiles), relative to the mean "
      f"(NDVI: difference from the mean)")
for ax, lab in (("x", "west -> east"), ("y", "south -> north")):
    print(f"   {lab}:")
    for k in props:
        m = acc[(k, ax)] / cnt[ax]
        rel = m - m.mean() if k == "ndvi" else m / m.mean()
        print(f"     {k:8s}: {' '.join(f'{z:+5.3f}' if k == 'ndvi' else f'{z:4.2f}' for z in rel)}")

# ---------- 3. pixel identity in the overlap ----------
M = 111_320.0
pairs = []
try:
    df = pd.read_csv(f"{A}/seam_pairs_{sy}.csv")
    df = df[(df.n_a > 200) & (df.n_b > 200)]
    df = df.reindex(np.log(df.ratio).abs().sort_values(ascending=False).index).head(6)
    pairs += [(k[:2], a_, b_, r_) for k, a_, b_, r_ in zip(df.kind, df.a, df.b, df.ratio)]
except FileNotFoundError:
    pass
pairs += [(k, a_, b_, np.nan) for k, a_, b_ in EXTRA.get(sy, [])]
print(f"\n== 3. {sy}: pixel identity of the two tiles' images over the same ground (+-150 m strip)")
for kind, a, b, ratio in pairs:
    w, s, e, n = clip.qq_cell(a)
    lat = (s + n) / 2
    if kind == "EW":
        dl = 150 / (M * np.cos(np.radians(lat)))
        bb = (e - dl, s + 0.1 * (n - s), e + dl, n - 0.1 * (n - s))
    else:
        bb = (w + 0.1 * (e - w), n - 150 / M, e - 0.1 * (e - w), n + 150 / M)
    with rasterio.open(f"{R}/{sy}/tiles/{a}.tif") as sa:
        win = from_bounds(*transform_bounds(4269, sa.crs, *bb), transform=sa.transform).round_offsets().round_lengths()
        xa = sa.read(window=win).astype(np.float32)
        ta, ca = sa.window_transform(win), sa.crs
    with rasterio.open(f"{R}/{sy}/tiles/{b}.tif") as sb:
        xb = np.zeros_like(xa)
        for i in range(4):
            reproject(rasterio.band(sb, i + 1), xb[i], dst_transform=ta, dst_crs=ca, resampling=Resampling.nearest)
        b_origin = sb.transform * (0, 0)
    ok = np.all(xa > 0, 0) & np.all(xb > 0, 0)
    ba, bb_ = xa[:3].mean(0), xb[:3].mean(0)
    r_raw = np.corrcoef(ba[ok], bb_[ok])[0, 1]
    sma, smb = uniform_filter(ba, 5), uniform_filter(bb_, 5)
    ok5 = uniform_filter(ok.astype(np.float32), 5) == 1
    r5 = np.corrcoef(sma[ok5], smb[ok5])[0, 1]
    mad = np.mean(np.abs(ba[ok] - bb_[ok]))
    same = np.mean(ba[ok] == bb_[ok])
    # grid phase of B relative to A (metres, modulo 1 m pixel)
    ph = np.array(b_origin) - np.array(ta * (0, 0))
    print(f"   {a} | {b}  ({kind}, count ratio B/A {ratio:.2f}): valid px {ok.sum():,}; "
          f"r {r_raw:.3f}, r(5x5) {r5:.3f}, mean |diff| {mad:.2f} DN, identical px {same:.2f}; "
          f"B grid phase vs A {np.mod(ph, 1).round(2)} m")
