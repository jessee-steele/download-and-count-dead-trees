"""Registration offset and double counting across quarter-quad seams.

Usage: python seam_pairs.py ST_YEAR [n_pairs]
For random pairs of neighbouring tiles (sharing an E-W or N-S QQ edge):
  1. In the overlap strip (both tiles imaged it; +-150 m of the shared edge), match tile A's
     raw md1 points to tile B's raw md1 points (nearest neighbour <= 8 m): median offset
     vector (B - A) in metres = relative misregistration, and match rate.
  2. Seam double counting: clipped points of A and B within 15 m of the edge; pairs with one
     point on each side closer than 3 m are the same tree counted twice (within one tile, md1
     peaks are >= 2 m apart). Compared with a control line 400 m inside tile A.
  3. Seam deficit: raw A points that fall in B's cell within 8 m of the edge and have a raw
     B match, but where B's matched point lies on A's side (so neither tile keeps it).
"""
import importlib.machinery
import os
import sys

import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
clip = importlib.machinery.SourceFileLoader("clip", f"{PIPE}/06_clip_points.py").load_module()
R = "/scratch/rxv7nr/naip_pc"
sy = sys.argv[1]
npairs = int(sys.argv[2]) if len(sys.argv) > 2 else 120
d_raw, d_clip = f"{R}/{sy}/inference/points", f"{R}/{sy}/inference/points_clipped"
files = sorted(f[:-5] for f in os.listdir(d_clip) if f.endswith(".gpkg"))
by_cell = {}
for sid in files:
    w, s, e, n = clip.qq_cell(sid)
    by_cell[(round(w / 0.0625), round(s / 0.0625))] = sid
pairs = []
for (i, j), sid in by_cell.items():
    if (i + 1, j) in by_cell:
        pairs.append(("EW-neighbour (shared N-S edge)", sid, by_cell[(i + 1, j)]))
    if (i, j + 1) in by_cell:
        pairs.append(("NS-neighbour (shared E-W edge)", sid, by_cell[(i, j + 1)]))
rng = np.random.default_rng(1)
pairs = [pairs[k] for k in rng.choice(len(pairs), size=min(npairs, len(pairs)), replace=False)]
print(f"{sy}: {len(files)} tiles; {len(pairs)} random neighbour pairs")


def load(path, crs):
    g = gpd.read_file(path)
    if "md1" in g.columns:
        g = g[g.md1 == 1]
    g = g.to_crs(crs)
    return np.c_[g.geometry.x, g.geometry.y], g.to_crs(4269)


rows = []
PROF = []
for kind, a, b in pairs:
    ga = gpd.read_file(f"{d_raw}/{a}.gpkg")
    crs = ga.crs  # tile A's UTM: metres
    ra, ra_ll = load(f"{d_raw}/{a}.gpkg", crs)
    rb, rb_ll = load(f"{d_raw}/{b}.gpkg", crs)
    ca, _ = load(f"{d_clip}/{a}.gpkg", crs)
    cb, _ = load(f"{d_clip}/{b}.gpkg", crs)
    if min(len(ra), len(rb), len(ca), len(cb)) < 20:
        continue
    wa, sa, ea, na = clip.qq_cell(a)
    # shared edge in lon/lat; project a dense line to UTM to get its position/orientation locally
    from pyproj import Transformer
    tf = Transformer.from_crs(4269, crs, always_xy=True)
    if kind.startswith("EW"):
        lons, lats = np.full(50, ea), np.linspace(sa, na, 50)
    else:
        lons, lats = np.linspace(wa, ea, 50), np.full(50, na)
    lx, ly = tf.transform(lons, lats)
    p0, p1 = np.array([lx[0], ly[0]]), np.array([lx[-1], ly[-1]])
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = np.array([u[1], -u[0]])            # normal; orient so that A's side is negative
    ca_side = np.median((ca - p0) @ nrm)
    if ca_side > 0:
        nrm = -nrm

    def sd(P):                               # signed distance to the edge (A side < 0)
        return (P - p0) @ nrm

    # 1. offset in the overlap strip
    sa_ = ra[np.abs(sd(ra)) < 150]
    sb_ = rb[np.abs(sd(rb)) < 150]
    if len(sa_) < 20 or len(sb_) < 20:
        continue
    dist, idx = cKDTree(sb_).query(sa_, distance_upper_bound=8)
    m = np.isfinite(dist)
    off = np.median(sb_[idx[m]] - sa_[m], axis=0) if m.sum() >= 10 else np.array([np.nan, np.nan])
    match = m.mean()
    # 2. double counts across the seam among clipped points
    na_ = ca[(sd(ca) < 0) & (sd(ca) > -15)]
    nb_ = cb[(sd(cb) >= 0) & (sd(cb) < 15)]
    dbl = int((cKDTree(nb_).query(na_, distance_upper_bound=3)[0] < 3).sum()) if len(na_) and len(nb_) else 0
    # control: same test across a virtual line 400 m inside A, using A's clipped points only
    sc = sd(ca) + 400
    ctl_a, ctl_b = ca[(sc < 0) & (sc > -15)], ca[(sc >= 0) & (sc < 15)]
    ctl = int((cKDTree(ctl_b).query(ctl_a, distance_upper_bound=3)[0] < 3).sum()) if len(ctl_a) and len(ctl_b) else 0
    # 3. edge densities of the clipped union (per m of edge, 0-15 m on each side)
    L = np.linalg.norm(p1 - p0)
    # same ground, two tiles: counts (all md1 raw points and conf >= 0.5) in the +-150 m strip
    ga_ll, gb_ll = ra_ll, rb_ll
    confa = ga_ll.conf.to_numpy()[np.abs(sd(ra)) < 150]
    confb = gb_ll.conf.to_numpy()[np.abs(sd(rb)) < 150]
    ratio = len(sb_) / len(sa_)
    ratio50 = (confb >= 0.5).sum() / max((confa >= 0.5).sum(), 1)
    mconf_a, mconf_b = np.median(confa), np.median(confb)
    # seam profile of the final (clipped) points: 10 m bands from -100 to +100 m
    prof = np.histogram(np.r_[sd(ca)[sd(ca) < 0], sd(cb)[sd(cb) >= 0]], np.arange(-100, 101, 10))[0]
    PROF.append(prof)
    rows.append(dict(ratio=ratio, ratio50=ratio50, mconf_a=mconf_a, mconf_b=mconf_b, n_a=len(sa_), n_b=len(sb_),
                     kind=kind, a=a, b=b, off_along=off @ u, off_across=off @ nrm, offset_m=np.linalg.norm(off),
                     match=match, dbl=dbl, ctl=ctl, n_edge=len(na_) + len(nb_), n_ctl=len(ctl_a) + len(ctl_b),
                     date_a=a.split("_")[-1], date_b=b.split("_")[-1], L=L))
import pandas as pd
df = pd.DataFrame(rows)
df["same_date"] = df.date_a == df.date_b
pd.set_option("display.width", 200)
print(f"pairs analysed: {len(df)}")
print("\n1. relative offset of B vs A in the overlap strip (median of matched points within 8 m):")
print(df.offset_m.describe(percentiles=[.25, .5, .75, .9]).round(2).to_string())
print(f"   share of pairs offset > 2 m: {(df.offset_m > 2).mean():.2f}; > 4 m: {(df.offset_m > 4).mean():.2f}")
print(f"   same flight date: {df.same_date.sum()} pairs, median offset {df[df.same_date].offset_m.median():.2f} m; "
      f"different dates: {(~df.same_date).sum()} pairs, median {df[~df.same_date].offset_m.median():.2f} m")
print(f"   median match rate within 8 m: {df.match.median():.2f}")
print("\n2. cross-line pairs closer than 3 m within +-15 m of the line (same tree counted on both sides):")
print(f"   seam: {df.dbl.sum():,} pairs among {df.n_edge.sum():,} points ({df.dbl.sum() / df.n_edge.sum():.3f} per point)")
print(f"   control line 400 m inside a tile: {df.ctl.sum():,} pairs among {df.n_ctl.sum():,} points ({df.ctl.sum() / max(df.n_ctl.sum(), 1):.3f} per point)")
print("\n   by offset across the seam (B moved toward A's side < 0 means overlap -> double counts expected):")
df["across_bin"] = pd.cut(df.off_across, [-50, -4, -2, -0.5, 0.5, 2, 4, 50])
print(df.groupby("across_bin", observed=True).apply(lambda g: pd.Series({"pairs": len(g), "dbl_per_edge_point": g.dbl.sum() / max(g.n_edge.sum(), 1)})).round(3).to_string())
print("\n   by kind:")
print(df.groupby("kind").agg(pairs=("dbl", "size"), median_offset=("offset_m", "median"),
                             dbl=("dbl", "sum"), n_edge=("n_edge", "sum")).to_string())
lr = np.log(df.ratio)
print("\n4. Same ground seen by two tiles (+-150 m strip): count ratio B/A")
print(f"   all points: median |log ratio| {np.median(np.abs(lr)):.3f} -> typical difference x{np.exp(np.median(np.abs(lr))):.2f}; "
      f"10-90% of ratios {np.percentile(df.ratio, 10):.2f}-{np.percentile(df.ratio, 90):.2f}")
print(f"   conf>=0.5 points: 10-90% of ratios {np.percentile(df.ratio50, 10):.2f}-{np.percentile(df.ratio50, 90):.2f}")
print(f"   median conf of points, tile A vs B: corr {np.corrcoef(df.mconf_a, df.mconf_b)[0,1]:.2f}; mean |diff| {np.mean(np.abs(df.mconf_a - df.mconf_b)):.3f}")
print(f"   strip point counts: median {np.median(df.n_a):.0f} per tile")
P = np.sum(PROF, axis=0).astype(float)
P = P / P[[0, 1, 2, 3, 16, 17, 18, 19]].mean()
print("\n5. Final clipped points across the seam (A side < 0 < B side), 10 m bands, relative to the 60-100 m bands:")
print("   " + " ".join(f"{v:.2f}" for v in P))
print(f"   bands adjacent to the seam (-10..+10 m): {P[9]:.2f} {P[10]:.2f}")
df.to_csv(f"/home/rxv7nr/download-and-count-dead-trees/analysis/seam_pairs_{sy}.csv", index=False)
