"""Do neighbouring tiles differ in image values over the same ground, and does that explain
their different dead-tree counts?

Usage: python seam_radiometry.py ST_YEAR
Reads seam_pairs_<ST_YEAR>.csv (from seam_pairs.py: tile pairs a, b, kind, and count ratios
B/A over the +-150 m strip around the shared edge). For each pair, reads both tiles' 1 m
pixels over the same ground (the strip +-150 m across the shared edge, inner 80% along it)
and compares per-band mean and standard deviation (contrast), and mean NDVI. Then relates
log(count ratio) to log(brightness ratio) etc. across pairs.
"""
import importlib.machinery
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
clip = importlib.machinery.SourceFileLoader("clip", f"{PIPE}/06_clip_points.py").load_module()
R = "/scratch/rxv7nr/naip_pc"
A = "/home/rxv7nr/download-and-count-dead-trees/analysis"
sy = sys.argv[1]
df = pd.read_csv(f"{A}/seam_pairs_{sy}.csv")
M = 111_320.0


def strip_bounds(row):
    w, s, e, n = clip.qq_cell(row.a)
    lat = (s + n) / 2
    if row.kind.startswith("EW"):          # shared N-S edge at lon = e
        dl = 150 / (M * np.cos(np.radians(lat)))
        pad = 0.1 * (n - s)
        return (e - dl, s + pad, e + dl, n - pad)
    dl = 150 / M                           # shared E-W edge at lat = n
    pad = 0.1 * (e - w)
    return (w + pad, n - dl, e - pad, n + dl)


def stats(sid, b4269):
    with rasterio.open(f"{R}/{sy}/tiles/{sid}.tif") as src:
        b = transform_bounds("EPSG:4269", src.crs, *b4269)
        win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        x = src.read(window=win).astype(np.float32)          # R, G, B, N
    valid = np.all(x > 0, axis=0)
    if valid.sum() < 1000:
        return None
    v = x[:, valid]
    ndvi = (v[3] - v[0]) / np.maximum(v[3] + v[0], 1)
    out = {f"mean_{c}": v[i].mean() for i, c in enumerate("RGBN")}
    out.update({f"std_{c}": v[i].std() for i, c in enumerate("RGBN")})
    out["ndvi"] = ndvi.mean()
    out["bright"] = v[:3].mean()
    return out


rows = []
for r in df.itertuples():
    bb = strip_bounds(r)
    sa, sb = stats(r.a, bb), stats(r.b, bb)
    if sa is None or sb is None:
        continue
    d = {"a": r.a, "b": r.b, "ratio": r.ratio, "ratio50": r.ratio50, "same_date": r.date_a == r.date_b}
    for k in sa:
        if k == "ndvi":
            d["d_ndvi"] = sb[k] - sa[k]
        else:
            d[f"lr_{k}"] = np.log(sb[k] / sa[k])
    rows.append(d)
x = pd.DataFrame(rows)
x.to_csv(f"{A}/seam_radiometry_{sy}.csv", index=False)
print(f"{sy}: {len(x)} tile pairs with image stats over identical ground")
print("\nHow different are two tiles' images of the same ground? |B/A - 1|, median and 90th percentile:")
for k in ["bright", "N", "std_R", "std_N"]:
    col = f"lr_mean_{k}" if k in "RGBN" else (f"lr_{k}" if k.startswith("std") else "lr_bright")
    v = np.abs(np.exp(x[col]) - 1)
    print(f"   {k:8s}: median {np.median(v):.3f}, p90 {np.percentile(v, 90):.3f}")
print(f"   NDVI difference: median |d| {x.d_ndvi.abs().median():.4f}, p90 {x.d_ndvi.abs().quantile(.9):.4f}")
lc, lc50 = np.log(x.ratio), np.log(x.ratio50.clip(lower=1e-3))
print("\nCorrelation across pairs with log(count ratio B/A)   [all points | conf>=0.5]:")
for col in ["lr_bright", "lr_mean_R", "lr_mean_G", "lr_mean_B", "lr_mean_N", "lr_std_R", "lr_std_G", "lr_std_B", "lr_std_N", "d_ndvi"]:
    print(f"   {col:12s} r = {np.corrcoef(x[col], lc)[0, 1]:+.2f} | {np.corrcoef(x[col], lc50)[0, 1]:+.2f}")
# how much of the count-ratio variance do image differences explain (OLS on all predictors)
X = np.c_[np.ones(len(x)), x[["lr_mean_R", "lr_mean_G", "lr_mean_B", "lr_mean_N", "lr_std_R", "lr_std_G", "lr_std_B", "lr_std_N", "d_ndvi"]]]
for lab, y in (("all points", lc), ("conf>=0.5", lc50)):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    r2 = 1 - res.var() / y.var()
    print(f"R2 of log(count ratio) on all image differences ({lab}): {r2:.2f}  "
          f"(spread of count ratio: sd of log {y.std():.3f} -> residual {res.std():.3f})")
small = (np.abs(x.lr_bright) < 0.02) & (np.abs(x.lr_std_N) < 0.03)
print(f"\nPairs whose images match closely (brightness within 2%, NIR contrast within 3%): {small.sum()}; "
      f"their count ratio 10-90%: {np.exp(np.percentile(lc[small], 10)):.2f}-{np.exp(np.percentile(lc[small], 90)):.2f} "
      f"vs all pairs {np.exp(np.percentile(lc, 10)):.2f}-{np.exp(np.percentile(lc, 90)):.2f}" if small.sum() >= 5 else "")
