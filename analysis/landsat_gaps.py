"""Where are the hectares without a Landsat value, and why?

Usage: python landsat_gaps.py ST_YEAR
Missing = cell covered in the hectare map (n_trees finite) but nirv_matched NaN (or valid_frac
< 0.5). Reports: share missing; how missing cells cluster in rows vs columns (horizontal
stripes -> many missing cells in the same rows); orientation of the stripes (angle of the
missing pattern, via the 2-D autocorrelation peak); relation to QQ lines (latitude of cells
mod 0.0625 deg); n_clear and widened_frac around them; and the same for the summer composite.
Also writes a small PNG of one 50 x 50 km window with the most missing cells.
"""
import sys

import numpy as np
import rasterio
from pyproj import Transformer

R = "/scratch/rxv7nr/naip_pc"
sy = sys.argv[1]
st, yr = sy.split("_")
with rasterio.open(f"{R}/{sy}/landsat_vi/landsat_vi_{st}_{yr}.tif") as s:
    d = list(s.descriptions)
    g = {k: s.read(d.index(k) + 1) for k in ["nirv_matched", "nirv_summer", "valid_frac_matched", "valid_frac_summer",
                                             "n_clear_matched", "widened_frac", "n_tiles"]}
    tr = s.transform
with rasterio.open(f"{R}/{sy}/hectares/hectares_{st}_{yr}.tif") as s:
    nt = s.read(list(s.descriptions).index("n_trees") + 1)
cov = np.isfinite(nt)
for comp in ("matched", "summer"):
    v = g[f"nirv_{comp}"]
    miss = cov & ~np.isfinite(v)
    part = cov & np.isfinite(v) & (g[f"valid_frac_{comp}"] < 0.5)
    print(f"\n== {sy} {comp}: covered cells {cov.sum():,}; no value {miss.sum():,} ({miss.sum() / cov.sum():.3%}); "
          f"value from < 50% of the cell {part.sum():,} ({part.sum() / cov.sum():.3%})")
    rows = miss.sum(1) / np.maximum(cov.sum(1), 1)
    cols = miss.sum(0) / np.maximum(cov.sum(0), 1)
    print(f"   share missing per row: p50 {np.median(rows[cov.sum(1) > 100]):.4f}, p99 {np.percentile(rows[cov.sum(1) > 100], 99):.4f}, "
          f"max {rows.max():.3f}; per column: p99 {np.percentile(cols[cov.sum(0) > 100], 99):.4f}, max {cols.max():.3f}")
# pattern of the matched gaps
miss = cov & ~np.isfinite(g["nirv_matched"])
r, c = np.nonzero(miss)
print(f"\nmatched gaps: n_clear_matched in neighbouring valid cells (within 3 cells): ", end="")
from scipy import ndimage
near = ndimage.binary_dilation(miss, iterations=3) & cov & np.isfinite(g["nirv_matched"])
print(f"mean {np.nanmean(g['n_clear_matched'][near]):.2f} vs all valid {np.nanmean(g['n_clear_matched'][cov & np.isfinite(g['nirv_matched'])]):.2f}; "
      f"widened_frac nearby {np.nanmean(g['widened_frac'][near]):.2f} vs all {np.nanmean(g['widened_frac']):.2f}")
# runs: length of horizontal vs vertical runs of missing cells
def runs(a):
    out = []
    for line in a:
        x = np.diff(np.r_[0, line.astype(np.int8), 0])
        st_, en = np.nonzero(x == 1)[0], np.nonzero(x == -1)[0]
        out.extend(en - st_)
    return np.array(out)
h, v = runs(miss), runs(miss.T)
print(f"runs of missing cells: along rows (E-W) mean {h.mean():.1f}, p90 {np.percentile(h, 90):.0f}, max {h.max()}; "
      f"along columns (N-S) mean {v.mean():.1f}, p90 {np.percentile(v, 90):.0f}, max {v.max()} (cells of 100 m)")
# orientation: principal axis of each connected gap (> 20 cells)
lab, k = ndimage.label(miss, structure=np.ones((3, 3)))
angs, lens, wids = [], [], []
for sl, i in zip(ndimage.find_objects(lab), range(1, k + 1)):
    yy, xx = np.nonzero(lab[sl] == i)
    if len(yy) < 20:
        continue
    cvm = np.cov(np.c_[xx, -yy].T)
    w, vec = np.linalg.eigh(cvm)
    a = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    angs.append((a + 90) % 180 - 90)
    lens.append(4 * np.sqrt(w[1]))
    wids.append(4 * np.sqrt(max(w[0], 0)))
angs = np.array(angs)
print(f"connected gaps >= 20 cells: {len(angs)}; long-axis angle from east (deg) p10/p50/p90 "
      f"{np.round(np.percentile(angs, [10, 50, 90]), 1)}; length p50 {np.median(lens) * 100:.0f} m, width p50 {np.median(wids) * 100:.0f} m")
# relation to QQ lines
X = tr.c + (c + 0.5) * tr.a
Y = tr.f + (r + 0.5) * tr.e
lon, lat = Transformer.from_crs(5070, 4269, always_xy=True).transform(X, Y)
QQ = 0.0625
fy = (lat / QQ) % 1
print("missing cells by position within the QQ cell (S -> N, 10 bins): " +
      " ".join(f"{v:.2f}" for v in np.histogram(fy, 10, (0, 1))[0] / (len(fy) / 10)))
print(f"missing cells with n_tiles: on QQ lines (n_tiles 2 neighbours) "
      f"{np.mean(ndimage.binary_dilation(g['n_tiles'] >= 2, iterations=1)[miss]):.3f}")
# window with most gaps -> PNG
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
W = 500
cnt = ndimage.uniform_filter(miss.astype(float), W)
i, j = np.unravel_index(np.argmax(cnt), cnt.shape)
i0, j0 = max(i - W // 2, 0), max(j - W // 2, 0)
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(g["nirv_matched"][i0:i0 + W, j0:j0 + W], cmap="viridis", vmin=0, vmax=0.35)
ax[0].set_title("nirv_matched (white = no value)")
m = np.where(cov, miss, np.nan)[i0:i0 + W, j0:j0 + W]
ax[1].imshow(m, cmap="Reds", vmin=0, vmax=1)
ax[1].set_title("missing (red) within hectare-map coverage")
ax[2].imshow(g["n_clear_matched"][i0:i0 + W, j0:j0 + W], cmap="magma", vmin=0, vmax=4)
ax[2].set_title("n_clear_matched")
x0, y0 = tr * (j0, i0)
lo, la = Transformer.from_crs(5070, 4326, always_xy=True).transform(x0 + W * 50, y0 - W * 50)
fig.suptitle(f"{sy}: 50 x 50 km window centred near {lo:.3f}, {la:.3f}")
out = f"/home/rxv7nr/download-and-count-dead-trees/analysis/landsat_gaps_{sy}.png"
fig.savefig(out, dpi=90, bbox_inches="tight")
print(f"PNG: {out} (window centre lon/lat {lo:.3f}, {la:.3f})")
