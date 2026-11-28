#!/usr/bin/env python3
"""One-off: empty (all-NaN) template on the snapped 100 m EPSG:5070 hectare grid covering the full
bounding box of the target-state boundaries, for maps that must cover whole states rather than
the merged NAIP map's extent (e.g. step 13 --template ... --all_cells for NLCD 1985 forest).
The grid is aligned with the merged map (same 100 m origin lattice).
Output: /scratch/rxv7nr/naip_pc/_merged/grid_target_states_100m.tif"""
import numpy as np, rasterio, geopandas as gpd
from rasterio.transform import from_origin
B = "/scratch/rxv7nr/naip_pc/_reference/state_boundaries/target_states_cb2025_dissolved_5070.shp"
REF = "/scratch/rxv7nr/naip_pc/_merged/hectares_merged_md1_clipped.tif"
OUT = "/scratch/rxv7nr/naip_pc/_merged/grid_target_states_100m.tif"
l, b, r, t = gpd.read_file(B).total_bounds
ref = rasterio.open(REF)
ox, oy = ref.transform.c % 100, ref.transform.f % 100          # lattice offset (0 for a snapped grid)
x0 = np.floor((l - ox) / 100) * 100 + ox - 100
y1 = np.ceil((t - oy) / 100) * 100 + oy + 100
w, h = int(np.ceil((r - x0) / 100)) + 1, int(np.ceil((y1 - b) / 100)) + 1
prof = dict(driver="GTiff", width=w, height=h, count=1, dtype="float32", crs="EPSG:5070",
            transform=from_origin(x0, y1, 100, 100), nodata=np.nan, compress="deflate", tiled=True,
            blockxsize=512, blockysize=512, sparse_ok=True)
with rasterio.open(OUT, "w", **prof) as o:
    o.set_band_description(1, "empty")
print(f"merged map {ref.width} x {ref.height} at ({ref.transform.c}, {ref.transform.f}); template {w} x {h} at ({x0}, {y1}) -> {OUT}")
