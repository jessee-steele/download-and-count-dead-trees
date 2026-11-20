"""Test 1: does the imagery itself jump at quarter-quad (QQ) lines (a mosaic seam where the
source photo / flight line changes), and do detections jump with it?

Usage: python flightline_step.py ST_YEAR
For the neighbour pairs in seam_pairs_<ST_YEAR>.csv (A, B share an edge; B lies on the + side),
using tile A's own image (which extends ~300 m past the edge), in 25 m bands of signed
distance to the edge from -500 to +200 m (inner 80% of the edge length):
  image: dark share (brightness below A's 10th percentile over the strip), texture (mean
         |gradient| of brightness), brightness, NDVI;
  points: A's raw md1 points (A's run only) and the map's points (A's clipped on the - side,
          B's clipped on the + side).
Step at a line L = log(mean over [L, L+100 m) / mean over [L-100 m, L)) (NDVI: difference).
Compares |step| at the QQ line (L = 0) with control lines inside A (L = -250 and -400 m):
a mosaic seam at the QQ line shows as |step at 0| >> control, in most pairs.
"""
import importlib.machinery
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
clip = importlib.machinery.SourceFileLoader("clip", f"{PIPE}/06_clip_points.py").load_module()
R = "/scratch/rxv7nr/naip_pc"
A = "/home/rxv7nr/download-and-count-dead-trees/analysis"
sy = sys.argv[1]
M = 111_320.0
EDGES = np.arange(-500, 201, 25)
LINES = {"QQ line (0)": 0, "control -250": -250, "control -400": -400}
df = pd.read_csv(f"{A}/seam_pairs_{sy}.csv")


def sdist(kind, lon, lat, w, s, e, n):
    if kind == "EW":
        return (lon - e) * M * np.cos(np.radians(lat))
    return (lat - n) * M


def band_mean(d, v):
    k = np.digitize(d, EDGES) - 1
    ok = (k >= 0) & (k < len(EDGES) - 1)
    return np.bincount(k[ok], v[ok], len(EDGES) - 1) / np.maximum(np.bincount(k[ok], minlength=len(EDGES) - 1), 1)


def band_count(d):
    return np.histogram(d, EDGES)[0].astype(float)


def step(prof, L, diff=False):
    i = np.searchsorted(EDGES, L)
    lo, hi = prof[i - 4:i].mean(), prof[i:i + 4].mean()
    if diff:
        return hi - lo
    return np.log(max(hi, 1e-6) / max(lo, 1e-6))


def pts(path, crs_ll=4269):
    g = gpd.read_file(path)
    if "md1" in g.columns:
        g = g[g.md1 == 1]
    g = g.to_crs(crs_ll)
    return g.geometry.x.to_numpy(), g.geometry.y.to_numpy()


rows = []
for r in df.itertuples():
    kind = r.kind[:2]
    w, s, e, n = clip.qq_cell(r.a)
    lat0 = (s + n) / 2
    if kind == "EW":
        dl = 1 / (M * np.cos(np.radians(lat0)))
        bb = (e - 500 * dl, s + 0.1 * (n - s), e + 200 * dl, n - 0.1 * (n - s))
        along = lambda lon, lat: (lat > s + 0.1 * (n - s)) & (lat < n - 0.1 * (n - s))
    else:
        bb = (w + 0.1 * (e - w), n - 500 / M, e - 0.1 * (e - w), n + 200 / M)
        along = lambda lon, lat: (lon > w + 0.1 * (e - w)) & (lon < e - 0.1 * (e - w))
    with rasterio.open(f"{R}/{sy}/tiles/{r.a}.tif") as src:
        win = from_bounds(*transform_bounds(4269, src.crs, *bb), transform=src.transform).round_offsets().round_lengths()
        x = src.read(window=win).astype(np.float32)
        tr, crs = src.window_transform(win), src.crs
    H, W = x.shape[1:]
    rr, cc = np.mgrid[0:H, 0:W]
    X, Y = tr * (cc + 0.5, rr + 0.5)
    lon, lat = Transformer.from_crs(crs, 4269, always_xy=True).transform(X, Y)
    valid = np.all(x > 0, 0) & along(lon, lat)
    if valid.sum() < 1e5:
        continue
    d = sdist(kind, lon, lat, w, s, e, n)
    br = x[:3].mean(0)
    gy, gx = np.gradient(br)
    p10 = np.percentile(br[valid], 10)
    ndvi = (x[3] - x[0]) / np.maximum(x[3] + x[0], 1)
    dv = d[valid]
    prof = {"dark": band_mean(dv, (br < p10)[valid].astype(np.float32)), "texture": band_mean(dv, np.hypot(gx, gy)[valid]),
            "bright": band_mean(dv, br[valid]), "ndvi": band_mean(dv, ndvi[valid])}
    # area per band (valid pixels, 1 m) to turn point counts into densities
    area = np.histogram(dv, EDGES)[0].astype(float)
    if (area[:-1] == 0).any():
        continue
    lo_, la_ = pts(f"{R}/{sy}/inference/points/{r.a}.gpkg")
    m = along(lo_, la_)
    prof["pts_A_raw"] = band_count(sdist(kind, lo_[m], la_[m], w, s, e, n)) / area
    la1, lb1 = pts(f"{R}/{sy}/inference/points_clipped/{r.a}.gpkg")
    lb2, lbb2 = pts(f"{R}/{sy}/inference/points_clipped/{r.b}.gpkg")
    ul, ua = np.r_[la1, lb2], np.r_[lb1, lbb2]
    m = along(ul, ua)
    prof["pts_map"] = band_count(sdist(kind, ul[m], ua[m], w, s, e, n)) / area
    row = {"a": r.a, "b": r.b, "kind": kind, "same_date": r.date_a == r.date_b}
    for k, p in prof.items():
        for lab, L in LINES.items():
            row[f"{k}|{lab}"] = step(p, L, diff=(k == "ndvi"))
        row[f"{k}|prof"] = p
    rows.append(row)

x = pd.DataFrame(rows)
print(f"{sy}: {len(x)} neighbour pairs (same flight date: {x.same_date.sum()})")
print("|step| = |log(mean 100 m after / 100 m before)| (NDVI: |difference|); median over pairs, "
      "and share of pairs whose QQ-line step is larger than both control steps (no seam: ~0.33)")
print(f"   {'':10s} {'QQ line':>9s} {'ctl -250':>9s} {'ctl -400':>9s} {'share QQ>both':>14s}")
for k in ["dark", "texture", "bright", "ndvi", "pts_A_raw", "pts_map"]:
    a0, a1, a2 = (x[f"{k}|{lab}"].abs() for lab in LINES)
    print(f"   {k:10s} {a0.median():9.3f} {a1.median():9.3f} {a2.median():9.3f} {np.mean((a0 > a1) & (a0 > a2)):14.2f}")
print("\nSigned QQ-line steps across pairs: does the map's detection step follow the image step?")
for k in ["dark", "texture", "bright", "ndvi"]:
    print(f"   corr(step {k}, step pts_map) = {np.corrcoef(x[f'{k}|QQ line (0)'], x['pts_map|QQ line (0)'])[0, 1]:+.2f};"
          f"  corr(step {k}, step pts_A_raw) = {np.corrcoef(x[f'{k}|QQ line (0)'], x['pts_A_raw|QQ line (0)'])[0, 1]:+.2f}")
print("\nMean |change| between adjacent 25 m bands, by position (band boundary, m from the QQ line):")
for k in ["dark", "texture", "pts_map"]:
    P = np.stack(x[f"{k}|prof"].to_numpy())
    dd = np.nanmean(np.abs(np.diff(np.log(np.maximum(P, 1e-6)), axis=1)), axis=0)
    print(f"   {k:8s} " + " ".join(f"{int(b):+d}:{v:.3f}" for b, v in zip(EDGES[1:-1], dd) if b >= -200))
x.drop(columns=[c for c in x.columns if c.endswith("|prof")]).to_csv(f"{A}/flightline_step_{sy}.csv", index=False)
