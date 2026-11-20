"""Compare inference points for one tile: min_distance 2 (pipeline) vs min_distance 1 (test).

Usage: python compare_min_distance.py <points_md2.gpkg> <points_md1.gpkg> <system_index>
Reports totals, totals inside the tile's quarter-quad cell (what clipping keeps), how the
two sets match point-for-point, where the extra md1 points sit relative to md2 points,
and dead trees per 100 m cell (EPSG:5070 grid, as step 7) inside the cell.
"""
import importlib.machinery
import sys

import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
sys.path.insert(0, PIPE)
clip = importlib.machinery.SourceFileLoader("clip", f"{PIPE}/06_clip_points.py").load_module()

f2, f1, sid = sys.argv[1:4]
g2, g1 = gpd.read_file(f2), gpd.read_file(f1)
print(f"Tile {sid}; CRS {g2.crs.to_epsg()} / {g1.crs.to_epsg()}")
w, s, e, n = clip.qq_cell(sid)


def in_cell(g):
    ll = g.to_crs(4269)
    x, y = ll.geometry.x.to_numpy(), ll.geometry.y.to_numpy()
    return (x >= w) & (x < e) & (y >= s) & (y < n)


def q(v):
    return " ".join(f"{np.percentile(v, p):.3f}" for p in (10, 25, 50, 75, 90)) if len(v) else "-"


c2, c1 = in_cell(g2), in_cell(g1)
print("\n== Totals                      md2 (pipeline)    md1 (test)    change")
for lab, a, b in [("all points in tile", len(g2), len(g1)), ("inside quarter-quad cell", c2.sum(), c1.sum()),
                  ("  ... with conf >= 0.5", (c2 & (g2.conf >= 0.5)).sum(), (c1 & (g1.conf >= 0.5)).sum())]:
    print(f"{lab:30s} {a:12,d} {b:14,d}   {b - a:+,d} ({100 * (b - a) / max(a, 1):+.1f}%)")

xy2 = np.c_[g2.geometry.x, g2.geometry.y]
xy1 = np.c_[g1.geometry.x, g1.geometry.y]
t2, t1 = cKDTree(xy2), cKDTree(xy1)
d1to2, _ = t2.query(xy1)          # each md1 point -> nearest md2 point
d2to1, _ = t1.query(xy2)
same1 = d1to2 < 1e-6
print("\n== Point-for-point")
print(f"md2 points also in md1 (same location): {(d2to1 < 1e-6).sum():,} of {len(g2):,}")
print(f"md2 points missing from md1:            {(d2to1 >= 1e-6).sum():,}")
print(f"md1 points not in md2 (new):            {(~same1).sum():,}")
new = g1[~same1]
dn = d1to2[~same1]
print("\n== The new md1 points")
print("distance to nearest md2 point (m):")
for lo, hi in [(0, 1.01), (1.01, 1.5), (1.5, 2.01), (2.01, 3.01), (3.01, 5.01), (5.01, 1e9)]:
    print(f"   {lo:4.1f}-{hi if hi < 1e8 else 'inf':>5} m: {((dn >= lo) & (dn < hi)).sum():8,d}")
print(f"conf quantiles p10/p25/p50/p75/p90  new: {q(new.conf.to_numpy())}")
print(f"                                    md2: {q(g2.conf.to_numpy())}")
# nearest-neighbour spacing within each set
nn2 = t2.query(xy2, k=2)[0][:, 1]
nn1 = t1.query(xy1, k=2)[0][:, 1]
print(f"\nnearest-neighbour spacing within set (m), p10/p25/p50/p75/p90:\n   md2: {q(nn2)}\n   md1: {q(nn1)}")
print(f"share of points with a neighbour within 1.5 m: md2 {(nn2 < 1.5).mean():.3f}, md1 {(nn1 < 1.5).mean():.3f}")

print("\n== Dead trees per 100 m cell (EPSG:5070 grid), points inside the quarter-quad cell")
for lab, g in [("md2", g2[c2]), ("md1", g1[c1])]:
    p = g.to_crs(5070)
    k = np.floor(p.geometry.x / 100).astype(np.int64) * 10**7 + np.floor(p.geometry.y / 100).astype(np.int64)
    cnt = np.unique(k, return_counts=True)[1]
    print(f"   {lab}: cells with points {len(cnt):,}; per-cell max {cnt.max()}, p99 {np.percentile(cnt, 99):.0f}, "
          f"p90 {np.percentile(cnt, 90):.0f}, mean {cnt.mean():.1f}")
