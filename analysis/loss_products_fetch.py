#!/usr/bin/env python3
"""
One-off: fetch Landsat-based forest loss products from Earth Engine, aggregated on the server
to a state-year's 100 m hectare grid (EPSG:5070, the exact grid of hectares_<ST>_<YEAR>.tif),
for comparison with the NAIP dead-tree maps (see loss_compare.py).

Products
  Hansen GFC v1.13   UMD/hansen/global_forest_change_2025_v1_13; lossyear 1..25 = 2001..2025
  LCMS v2025-11      projects/gtac-data-publish/assets/LCMS/Product_Version/2025-11, CONUS,
                     annual Change (cause of change) classes:
                       1 Wind, 2 Hurricane, 3 Snow/Ice transition, 4 Desiccation, 5 Inundation,
                       6 Prescribed fire, 7 Wildfire, 8 Mechanical land transformation, 9 Tree removal,
                       10 Defoliation, 11 Southern pine beetle, 12 Insect/disease/drought stress,
                       13 Other loss, 14 Successional growth, 15 Stable, 16 Non-processing
                     lcms_loss = any of 1,2,6-13 (vegetation loss; hydrologic/snow classes excluded)
                     lcms_stress = 10,11,12; lcms_fire = 6,7; lcms_removal = 8,9

For the NAIP year Y and each window (w5: Y-5..Y, w10: Y-10..Y, all: product start..Y), every band
is the FRACTION OF THE HECTARE (area-weighted mean of the 30 m pixels, reduceResolution) where
the product mapped that kind of loss in at least one year of the window:
  hansen_loss_<w>, lcms_loss_<w>, lcms_stress_<w>, lcms_fire_<w>, lcms_removal_<w>
plus
  lcms_slowprob_max_w5   hectare mean of each pixel's maximum raw Slow Loss probability, Y-5..Y (0-100)
  lcms_fastprob_max_w5   same for Fast Loss
  hansen_treecover2000   hectare mean of 2000 canopy cover (%)
  lcms_lc_trees, lcms_lc_treemix, lcms_lc_nontree   LCMS land cover in year Y: share of the hectare in
                         Trees (1) / tree mixes with shrubs, grass or barren (2-5) / everything else

--landcover_only: instead, the LCMS land cover of year Y split finer (share of the hectare):
  lc_trees (1), lc_shrub_trees (3), lc_grass_trees (4), lc_barren_trees (5), lc_shrub_grass (7-10),
  lc_barren (11-12), lc_other (13-14: snow/ice, water) -> <out>/loss_products_<ST>_<YEAR>_lc.tif

--merged: instead of a state-year hectare map, use the window of the merged multi-state map
(_merged/hectares_merged_md1_clipped_watermasked_forest1985.tif grid) covering one state, keeping only
cells inside that state (merged_state_id.tif from make_state_id_raster.py) that have data; the year
is that state's NAIP year in the merged map (unless --year is given). Output
<out>/loss_products_merged_<ST>_<YEAR>[_lc].tif on that window of the merged grid.
Earth Engine compute is profiled on every request and the total EECU-seconds printed.

Output: <out>/loss_products_<ST>_<YEAR>.tif (float32, NaN outside the hectare map's data), one
request per block of the grid (blocks with no hectare data are skipped). Uses the GEE service
account of download_naip_from_gee (init_ee). Run through sbatch (loss_products_fetch.sbatch).
"""
import argparse
import io
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/download-and-count-dead-trees/download_naip_from_gee/pipeline"))
ROOT = "/scratch/rxv7nr/naip_pc"
LCMS = "projects/gtac-data-publish/assets/LCMS/Product_Version/2025-11"
HANSEN = "UMD/hansen/global_forest_change_2025_v1_13"
LOSS = [1, 2, 6, 7, 8, 9, 10, 11, 12, 13]
GROUPS = {"loss": LOSS, "stress": [10, 11, 12], "fire": [6, 7], "removal": [8, 9]}


def build_image(ee, year):
    col = ee.ImageCollection(LCMS).filter(ee.Filter.eq("study_area", "CONUS"))
    proj = col.first().select("Change").projection()
    h = ee.Image(HANSEN)
    hproj = h.select("lossyear").projection()
    ly = h.select("lossyear").unmask(0)
    wins = {"w5": year - 5, "w10": year - 10, "all": 1985}
    bands = []
    for w, y0 in wins.items():
        hy0 = max(y0, 2001) - 2000
        bands.append(ly.gte(hy0).And(ly.lte(year - 2000)).setDefaultProjection(hproj).rename(f"hansen_loss_{w}"))
        sub = col.filter(ee.Filter.rangeContains("year", y0, year)).select("Change")
        for g, cls in GROUPS.items():
            hit = sub.map(lambda im, cls=cls: im.remap(cls, [1] * len(cls), 0)).max()
            bands.append(hit.unmask(0).setDefaultProjection(proj).rename(f"lcms_{g}_{w}"))
    sub5 = col.filter(ee.Filter.rangeContains("year", year - 5, year))
    bands.append(sub5.select("Change_Raw_Probability_Slow_Loss").max().setDefaultProjection(proj)
                 .rename("lcms_slowprob_max_w5"))
    bands.append(sub5.select("Change_Raw_Probability_Fast_Loss").max().setDefaultProjection(proj)
                 .rename("lcms_fastprob_max_w5"))
    bands.append(h.select("treecover2000").rename("hansen_treecover2000"))
    lc = col.filter(ee.Filter.eq("year", year)).first().select("Land_Cover")
    bands.append(lc.eq(1).setDefaultProjection(proj).rename("lcms_lc_trees"))
    bands.append(lc.gte(2).And(lc.lte(5)).setDefaultProjection(proj).rename("lcms_lc_treemix"))
    bands.append(lc.gte(6).And(lc.lte(14)).setDefaultProjection(proj).rename("lcms_lc_nontree"))
    img = ee.Image.cat(bands).toFloat()
    return img.reduceResolution(ee.Reducer.mean(), maxPixels=1024)


LC_FINE = {"lc_trees": [1], "lc_shrub_trees": [3], "lc_grass_trees": [4], "lc_barren_trees": [5],
           "lc_shrub_grass": [7, 8, 9, 10], "lc_barren": [11, 12], "lc_other": [13, 14]}


def build_lc_image(ee, year):
    col = ee.ImageCollection(LCMS).filter(ee.Filter.eq("study_area", "CONUS"))
    proj = col.first().select("Change").projection()
    lc = col.filter(ee.Filter.eq("year", year)).first().select("Land_Cover")
    img = ee.Image.cat([lc.remap(c, [1] * len(c), 0).setDefaultProjection(proj).rename(k) for k, c in LC_FINE.items()])
    return img.toFloat().reduceResolution(ee.Reducer.mean(), maxPixels=1024)


def profile_eecu(ee, ids):
    """Sum EECU-seconds over Earth Engine profiles (as download_naip_from_gee/pipeline/05_eecu_probe.py)."""
    import re
    get = ee.ApiFunction.lookup("Profile.getProfiles").call
    total = 0.0
    for k in range(0, len(ids), 40):
        for attempt in range(8):
            try:
                text = get(ids=ids[k:k + 40]).getInfo()
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        else:
            print("  could not fetch some profiles; EECU total is a lower bound", flush=True)
            continue
        header = None
        for line in text.splitlines():
            cols = re.split(r"\s{2,}", line.strip())
            if header is None and any("EECU" in c for c in cols):
                header = next(i for i, c in enumerate(cols) if "EECU" in c)
                continue
            if header is not None and len(cols) > header:
                try:
                    total += float(cols[header])
                except ValueError:
                    pass
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="OR")
    ap.add_argument("--year", type=int, default=None, help="Default 2022, or the state's merged-map year with --merged")
    ap.add_argument("--merged", action="store_true")
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--out", default=os.path.join(ROOT, "_analysis", "loss_compare"))
    ap.add_argument("--landcover_only", action="store_true")
    a = ap.parse_args()
    import ee
    import rasterio
    import naip_common as nc
    nc.init_ee()
    if a.merged:
        import pandas as pd
        from rasterio.windows import Window
        sid = pd.read_csv(os.path.join(a.out, "merged_state_id.csv"))
        row = sid[sid.state == a.state].iloc[0]
        a.year = a.year or int(row.year)
        ids_src = rasterio.open(os.path.join(a.out, "merged_state_id.tif"))
        ids = ids_src.read(1)
        rr, cc = np.nonzero(ids == row.id)
        win = Window(cc.min(), rr.min(), cc.max() - cc.min() + 1, rr.max() - rr.min() + 1)
        ref = os.path.join(ROOT, "_merged", "hectares_merged_md1_clipped_watermasked_forest1985.tif")
        src = rasterio.open(ref)
        assert src.transform == ids_src.transform
        has = np.isfinite(src.read(1, window=win)) & (ids[win.row_off:win.row_off + win.height,
                                                          win.col_off:win.col_off + win.width] == row.id)
        T = src.window_transform(win)

        class _R:      # window stand-in for the state-year map below
            width, height, crs, transform = int(win.width), int(win.height), src.crs, T
        r = _R()
        tag = f"merged_{a.state}_{a.year}"
        print(f"{a.state}: merged-map window {win}, year {a.year}, cells with data {has.sum():,}", flush=True)
    else:
        a.year = a.year or 2022
        ref = os.path.join(ROOT, f"{a.state}_{a.year}", "hectares", f"hectares_{a.state}_{a.year}.tif")
        r = rasterio.open(ref)
        has = np.isfinite(r.read(1))
        T = r.transform
        tag = f"{a.state}_{a.year}"
    img = build_lc_image(ee, a.year) if a.landcover_only else build_image(ee, a.year)
    names = img.bandNames().getInfo()
    print(f"{ref}: {r.width} x {r.height}; {len(names)} bands: {names}", flush=True)
    out = np.full((len(names), r.height, r.width), np.nan, np.float32)
    blocks = [(r0, c0) for r0 in range(0, r.height, a.block) for c0 in range(0, r.width, a.block)
              if has[r0:r0 + a.block, c0:c0 + a.block].any()]
    print(f"{len(blocks)} blocks with data", flush=True)
    t0 = time.time()
    prof_ids = []
    for i, (r0, c0) in enumerate(blocks):
        h, w = min(a.block, r.height - r0), min(a.block, r.width - c0)
        x0, y0 = T * (c0, r0)
        req = {"expression": img, "fileFormat": "NPY",
               "grid": {"dimensions": {"width": w, "height": h}, "crsCode": "EPSG:5070",
                        "affineTransform": {"scaleX": T.a, "shearX": 0, "translateX": x0,
                                            "shearY": 0, "scaleY": T.e, "translateY": y0}}}
        for attempt in range(6):
            try:
                with ee.data.profiling(prof_ids.append):
                    arr = np.load(io.BytesIO(ee.data.computePixels(req)))
                break
            except Exception as e:  # transient EE errors: back off and retry
                print(f"  block {i} attempt {attempt}: {str(e)[:200]}", flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit(f"block {i} at row {r0} col {c0} failed")
        for k, nm in enumerate(names):
            out[k, r0:r0 + h, c0:c0 + w] = arr[nm]
        if i % 10 == 0 or i == len(blocks) - 1:
            print(f"  {i + 1}/{len(blocks)} blocks, {time.time() - t0:.0f}s", flush=True)
    out[:, ~has] = np.nan
    eecu = profile_eecu(ee, prof_ids)
    print(f"Earth Engine compute: {eecu:,.0f} EECU-s ({eecu / 3600:.2f} EECU-h) for {len(blocks)} blocks "
          f"({eecu / max(len(blocks), 1):.1f} per block; {len(prof_ids)} profiles)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, f"loss_products_{tag}{'_lc' if a.landcover_only else ''}.tif")
    prof = dict(driver="GTiff", width=r.width, height=r.height, count=len(names), dtype="float32", crs=r.crs,
                transform=T, nodata=np.nan, compress="deflate", predictor=3, tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(dst, "w", **prof) as o:
        for k, nm in enumerate(names):
            o.write(out[k], k + 1)
            o.set_band_description(k + 1, nm)
    print(f"wrote {dst}", flush=True)
    for k, nm in enumerate(names):
        v = out[k][has]
        print(f"  {nm:<24} mean {np.nanmean(v):.4f}  share > 0: {np.mean(v > 0):.3%}", flush=True)


if __name__ == "__main__":
    main()
