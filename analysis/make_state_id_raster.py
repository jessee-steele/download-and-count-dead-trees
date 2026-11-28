#!/usr/bin/env python3
"""
One-off: state membership on the merged 100 m hectare grid, for per-state analyses of the merged
maps (loss_products_fetch.py --merged, loss_compare_state.py).

Each cell gets the 1-based index of the target state whose boundary contains the cell centre
(target_states_cb2025_5070.shp, order of its STUSPS column), 0 = outside every state.
Output: /scratch/rxv7nr/naip_pc/_analysis/loss_compare/merged_state_id.tif (uint8) and
merged_state_id.csv (id, state, NAIP year of that state in the merged map, cells).
Run through sbatch (about 1 GB of memory).
"""
import os

import numpy as np
import pandas as pd

ROOT = "/scratch/rxv7nr/naip_pc"
REF = os.path.join(ROOT, "_merged", "hectares_merged_md1_clipped_watermasked_forest1985.tif")
BOUND = os.path.join(ROOT, "_reference", "state_boundaries", "target_states_cb2025_5070.shp")
OUT = os.path.join(ROOT, "_analysis", "loss_compare")


def main():
    import geopandas as gpd
    import rasterio
    from rasterio.features import rasterize
    r = rasterio.open(REF)
    b = gpd.read_file(BOUND).to_crs(r.crs)
    ids = rasterize([(g, i + 1) for i, g in enumerate(b.geometry)], out_shape=r.shape, transform=r.transform,
                    fill=0, dtype="uint8")
    os.makedirs(OUT, exist_ok=True)
    prof = dict(driver="GTiff", width=r.width, height=r.height, count=1, dtype="uint8", crs=r.crs, transform=r.transform,
                nodata=0, compress="deflate", tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(os.path.join(OUT, "merged_state_id.tif"), "w", **prof) as o:
        o.write(ids, 1)
        o.set_band_description(1, "state_id (see merged_state_id.csv)")
    src = pd.read_csv(os.path.join(ROOT, "_merged", "hectares_merged_md1_sources.csv"))
    yr = dict(zip(src.state, src.year))
    cnt = np.bincount(ids.ravel(), minlength=len(b) + 1)
    tab = pd.DataFrame(dict(id=range(1, len(b) + 1), state=b.STUSPS.values,
                            year=[yr.get(s, -1) for s in b.STUSPS], cells=cnt[1:]))
    tab.to_csv(os.path.join(OUT, "merged_state_id.csv"), index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
