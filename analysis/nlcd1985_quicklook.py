#!/usr/bin/env python3
"""One-off: quicklook PNG and summary of the stitched NLCD 1985 forest-fraction map
(_merged/nlcd1985_forest_frac_clipped.tif): forest hectares per state (cells x share) and
1 km mean forest share. Output: _analysis/nlcd1985/nlcd1985_forest_frac_quicklook.png"""
import numpy as np, rasterio, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from rasterio.features import rasterize
F = "/scratch/rxv7nr/naip_pc/_merged/nlcd1985_forest_frac_clipped.tif"
B = "/scratch/rxv7nr/naip_pc/_reference/state_boundaries/target_states_cb2025_5070.shp"
s = rasterio.open(F)
x = s.read(1)
print(s.descriptions, s.shape)
b = gpd.read_file(B)
lab = rasterize([(g, i + 1) for i, g in enumerate(b.geometry)], out_shape=s.shape, transform=s.transform, fill=0, dtype="uint8")
for i, st in enumerate(b.STUSPS):
    v = x[(lab == i + 1) & np.isfinite(x)]
    print(f"{st}: {v.size / 1e6:6.1f} M ha with data; forest {np.nansum(v) / 1e6:6.2f} M ha ({np.nanmean(v):.1%})")
K = 10
H, W = (s.height // K) * K, (s.width // K) * K
c = np.nanmean(x[:H, :W].reshape(H // K, K, W // K, K), axis=(1, 3))
fig, ax = plt.subplots(figsize=(10, 11), facecolor="#fcfcfb")
ax.set_facecolor("#fcfcfb")
ext = (s.transform.c, s.transform.c + W * 100, s.transform.f - H * 100, s.transform.f)
im = ax.imshow(c, extent=ext, cmap=LinearSegmentedColormap.from_list("b", ["#eef4fb", "#2a78d6", "#0b2f5e"]), vmin=0, vmax=1,
               interpolation="nearest")
b.boundary.plot(ax=ax, color="#6b6b66", lw=0.5)
ax.set_xticks([]); ax.set_yticks([])
[sp.set_visible(False) for sp in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01); cb.set_label("Forest share (NLCD classes 41/42/43/90)"); cb.outline.set_visible(False)
ax.set_title("Annual NLCD 1985 forest share, mean per 1 km cell (from the 1 ha map)", loc="left", fontsize=12)
fig.tight_layout()
out = "/scratch/rxv7nr/naip_pc/_analysis/nlcd1985/nlcd1985_forest_frac_quicklook.png"
fig.savefig(out, dpi=150, facecolor="#fcfcfb")
print("wrote", out)
