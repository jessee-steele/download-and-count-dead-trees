"""Do hectare counts or point densities change near quarter-quad (QQ) boundaries?

Usage: python seam_check.py ST_YEAR [n_tiles_for_point_test]
A. Hectare raster: for fully covered cells, mean n_trees (and conf50, covered_frac) by
   distance from the cell centre to the nearest QQ boundary line (multiples of 0.0625 deg
   in NAD83). A seam artefact shows up as a spike or dip in the first bins.
B. Clipped points (sample of tiles): point density (points per ha) by distance from the
   point to its own QQ cell edge, inside the cell. Duplicates near the edge -> spike;
   points lost near the edge -> dip. Also the same for the raw (unclipped) points just
   outside the edge, to see what the neighbour overlap holds.
"""
import importlib.machinery
import os
import sys

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
sys.path.insert(0, PIPE)
clip = importlib.machinery.SourceFileLoader("clip", f"{PIPE}/06_clip_points.py").load_module()
R = "/scratch/rxv7nr/naip_pc"
sy = sys.argv[1]
ntiles = int(sys.argv[2]) if len(sys.argv) > 2 else 200
QQ = 0.0625
M_PER_DEG = 111_320.0

# ---------- A. hectare raster profile ----------
with rasterio.open(f"{R}/{sy}/hectares/hectares_{sy}.tif") as s:
    b = list(s.descriptions)
    n = s.read(b.index("n_trees") + 1)
    n50 = s.read(b.index("n_trees_conf50") + 1)
    cov = s.read(b.index("covered_frac") + 1)
    tr = s.transform
ok = cov >= 0.999
r, c = np.nonzero(ok)
x = tr.c + (c + 0.5) * tr.a
y = tr.f + (r + 0.5) * tr.e
lon, lat = Transformer.from_crs(5070, 4269, always_xy=True).transform(x, y)
dlat = np.abs(lat / QQ - np.round(lat / QQ)) * QQ * M_PER_DEG
dlon = np.abs(lon / QQ - np.round(lon / QQ)) * QQ * M_PER_DEG * np.cos(np.radians(lat))
d = np.minimum(dlat, dlon)
vals, vals50 = n[ok], n50[ok]
print(f"== A. {sy}: {ok.sum():,} fully covered cells; mean n_trees by distance of cell centre to nearest QQ line")
print("   (a cell centre within 50 m means the 100 m cell straddles the line)")
edges = [0, 50, 100, 150, 200, 300, 500, 1000, 2000, 1e9]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (d >= lo) & (d < hi)
    if m.any():
        print(f"   {lo:5.0f}-{hi if hi < 1e8 else 'inf':>5} m: cells {m.sum():9,d}  mean n_trees {vals[m].mean():6.2f}  "
              f"median {np.median(vals[m]):4.0f}  mean conf50 {vals50[m].mean():6.2f}  share with 0 trees {np.mean(vals[m] == 0):.3f}")
# separately along lat lines (E-W) and lon lines (N-S)
for name, dd in (("E-W lines (latitude)", dlat), ("N-S lines (longitude)", dlon)):
    near, far = dd < 50, (dd >= 300) & (dd < 2000)
    print(f"   {name}: straddling cells mean {vals[near].mean():.2f} vs 300-2000 m away {vals[far].mean():.2f} "
          f"(ratio {vals[near].mean() / vals[far].mean():.3f})")

# ---------- B. point density vs distance to own cell edge ----------
dpts = f"{R}/{sy}/inference/points_clipped"
draw = f"{R}/{sy}/inference/points"
files = sorted(os.listdir(dpts))
rng = np.random.default_rng(0)
pick = rng.choice(len(files), size=min(ntiles, len(files)), replace=False)
bins = np.array([0, 10, 25, 50, 100, 200, 400, 800, 1500])
inside = np.zeros(len(bins) - 1)
area_in = np.zeros(len(bins) - 1)
outside = np.zeros(len(bins) - 1)
area_out = np.zeros(len(bins) - 1)
dup_in = 0
total_in = 0
for i in pick:
    sid = files[i][:-5]
    w, s, e, nn = clip.qq_cell(sid)
    latc = (s + nn) / 2
    kx = M_PER_DEG * np.cos(np.radians(latc))
    W, H = (e - w) * kx, (nn - s) * M_PER_DEG
    for path, inner in ((f"{dpts}/{files[i]}", True), (f"{draw}/{files[i]}", False)):
        g = gpd.read_file(path)
        if "md1" in g.columns:
            g = g[g.md1 == 1]
        ll = g.to_crs(4269)
        px, py = ll.geometry.x.to_numpy(), ll.geometry.y.to_numpy()
        inc = (px >= w) & (px < e) & (py >= s) & (py < nn)
        if inner:
            px, py = px[inc], py[inc]
            dd = np.minimum.reduce([(px - w) * kx, (e - px) * kx, (py - s) * M_PER_DEG, (nn - py) * M_PER_DEG])
            inside += np.histogram(dd, bins)[0]
            xy = np.round(np.c_[px, py], 7)
            total_in += len(xy)
            dup_in += len(xy) - len(np.unique(xy, axis=0))
            # area of the band [a, b) inside a W x H rectangle
            for k in range(len(bins) - 1):
                a, bb = bins[k], bins[k + 1]
                area_in[k] += max(W - 2 * a, 0) * max(H - 2 * a, 0) - max(W - 2 * bb, 0) * max(H - 2 * bb, 0)
        else:
            px, py = px[~inc], py[~inc]
            dx = np.maximum.reduce([w - px, np.zeros_like(px), px - e]) * kx
            dy = np.maximum.reduce([s - py, np.zeros_like(py), py - nn]) * M_PER_DEG
            dd = np.maximum(dx, dy)
            outside += np.histogram(dd, bins[:6])[0].tolist() + [0] * (len(bins) - 6)
            for k in range(5):
                a, bb = bins[k], bins[k + 1]
                area_out[k] += (W + 2 * bb) * (H + 2 * bb) - (W + 2 * a) * (H + 2 * a)
print(f"\n== B. {sy}: {len(pick)} random tiles; md1 point density by distance to the tile's own QQ cell edge")
print(f"   exact duplicate locations among kept points: {dup_in} of {total_in:,}")
for k in range(len(bins) - 1):
    di = inside[k] / (area_in[k] / 1e4) if area_in[k] else float("nan")
    do = outside[k] / (area_out[k] / 1e4) if area_out[k] else float("nan")
    print(f"   {bins[k]:5.0f}-{bins[k+1]:5.0f} m: inside cell {di:7.2f} pts/ha" + (f" | just outside (raw, overlap) {do:7.2f} pts/ha" if k < 5 else ""))
