#!/usr/bin/env python3
"""
Consequences pilot: Earth Engine time series for the sampled hectares (consequences_sample.py).

Per hectare (100 m cell, EPSG:5070; area-weighted mean of 30 m pixels, reduceRegions):
  Landsat C2 L2 (L5 TM, L7 ETM+ until 2021, L8/L9 OLI; Tier 1), clear observations (QA_PIXEL bits 0-5 clear),
  15 Jun - 15 Sep of each year 1990-2024, per-pixel MEDIAN of:
     nirv_<y>   NDVI * NIR      savi_<y>  1.5 (NIR-Red)/(NIR+Red+0.5)      (TM/ETM+ red/NIR harmonised to OLI as
                                                                            step 12, Roy et al. 2016)
     lst_<y>    land-surface temperature, deg C (ST_B6 / ST_B10, Collection 2 scaling)
     nobs_<y>   number of clear observations (mean over the hectare's pixels)
  agb_<y>, agbsd_<y>  ESA CCI biomass v5 (Mg/ha; 2007, 2010, 2015-2022)      [projects/sat-io/open-datasets/ESA/ESA_CCI_AGB]
  et_<y>, etgs_<y>    OpenET ensemble ET (mm): calendar-year total and May-Sep total, 2000-2024
  elev, slope, aspect 3DEP 10 m
Output: _analysis/consequences/ts_<ST>.csv (id + the variables; appended per request, so a rerun resumes).
Earth Engine compute is profiled (EECU printed per request and in total). --limit N for a cost probe.
Run through sbatch (consequences_fetch.sbatch --state OR|CO).
"""
import argparse
import csv
import os
import re
import sys
import time

sys.path.insert(0, os.path.expanduser("~/download-and-count-dead-trees/download_naip_from_gee/pipeline"))
D = "/scratch/rxv7nr/naip_pc/_analysis/consequences"
YEARS = list(range(1990, 2025))
ET_YEARS = list(range(2000, 2025))
OPENET = ["projects/openet/assets/ensemble/conus/gridmet/monthly/v2_0", "OpenET/ENSEMBLE/CONUS/GRIDMET/MONTHLY/v2_0"]


_CACHE = {}


def build_groups(ee, region=None):
    """List of (band names, image): Landsat in 5-year groups, then biomass + ET + terrain."""
    def prep(img, red, nir, st, harm):
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(0b111111).eq(0)
        r = img.select(red).multiply(0.0000275).add(-0.2)
        n = img.select(nir).multiply(0.0000275).add(-0.2)
        if harm:
            r, n = r.multiply(0.9047).add(0.0061), n.multiply(0.8462).add(0.0412)
        ok = clear.And(r.gt(0)).And(r.lt(1)).And(n.gt(0)).And(n.lt(1))
        ndvi = n.subtract(r).divide(n.add(r))
        nirv = ndvi.multiply(n).rename("nirv")
        savi = n.subtract(r).multiply(1.5).divide(n.add(r).add(0.5)).rename("savi")
        lst = img.select(st).multiply(0.00341802).add(149.0).subtract(273.15).rename("lst")
        # copy the acquisition time: derived images lose it, and the per-year filterDate below needs it
        # (cast to float: harmonised and unharmonised sensors otherwise get different value-range types, and a
        #  composite of mixed types fails)
        return ee.Image(ee.Image.cat([nirv, savi, lst]).toFloat().updateMask(ok)
                        .copyProperties(img, ["system:time_start"]))

    def col(name):
        c = ee.ImageCollection(name)
        return c.filterBounds(region) if region is not None else c

    l5 = col("LANDSAT/LT05/C02/T1_L2").map(lambda i: prep(i, "SR_B3", "SR_B4", "ST_B6", True))
    l7 = (col("LANDSAT/LE07/C02/T1_L2").filterDate("1999-01-01", "2022-01-01")
          .map(lambda i: prep(i, "SR_B3", "SR_B4", "ST_B6", True)))
    l8 = col("LANDSAT/LC08/C02/T1_L2").map(lambda i: prep(i, "SR_B4", "SR_B5", "ST_B10", False))
    l9 = col("LANDSAT/LC09/C02/T1_L2").map(lambda i: prep(i, "SR_B4", "SR_B5", "ST_B10", False))
    ls = l5.merge(l7).merge(l8).merge(l9)     # each already restricted to the request's region (col())
    groups = []
    for k in range(0, len(YEARS), 5):
        bands, names = [], []
        for y in YEARS[k:k + 5]:
            c = ls.filterDate(f"{y}-06-15", f"{y}-09-16")
            med = c.median()
            bands += [med.select("nirv").rename(f"nirv_{y}"), med.select("savi").rename(f"savi_{y}"),
                      med.select("lst").rename(f"lst_{y}"), c.select("nirv").count().rename(f"nobs_{y}")]
            names += [f"nirv_{y}", f"savi_{y}", f"lst_{y}", f"nobs_{y}"]
        groups.append((names, ee.Image.cat(bands).toFloat()))
    bands, names = [], []
    agb = ee.ImageCollection("projects/sat-io/open-datasets/ESA/ESA_CCI_AGB")
    if "agb" not in _CACHE:
        _CACHE["agb"] = [(i["id"], ee.Date(i["properties"]["system:time_start"]).get("year").getInfo())
                         for i in agb.toList(agb.size()).getInfo()]
    for img_id, y in _CACHE["agb"]:
        im = ee.Image(img_id)
        bands += [im.select("AGB").rename(f"agb_{y}").toFloat(), im.select("SD").rename(f"agbsd_{y}").toFloat()]
        names += [f"agb_{y}", f"agbsd_{y}"]
    if "et" not in _CACHE:
        for path in OPENET:
            try:
                ee.ImageCollection(path).limit(1).size().getInfo()
                _CACHE["et"] = path
                break
            except Exception:
                continue
    et = ee.ImageCollection(_CACHE["et"]).select("et_ensemble_mad")
    for y in ET_YEARS:
        bands += [et.filterDate(f"{y}-01-01", f"{y + 1}-01-01").sum().rename(f"et_{y}"),
                  et.filterDate(f"{y}-05-01", f"{y}-10-01").sum().rename(f"etgs_{y}")]
        names += [f"et_{y}", f"etgs_{y}"]
    dem = ee.ImageCollection("USGS/3DEP/10m_collection").mosaic().select("elevation")
    dem = dem.setDefaultProjection(ee.ImageCollection("USGS/3DEP/10m_collection").first().projection())
    terr = ee.Terrain.products(dem)
    bands += [terr.select("elevation").rename("elev"), terr.select("slope"), terr.select("aspect")]
    names += ["elev", "slope", "aspect"]
    groups.append((names, ee.Image.cat(bands).toFloat()))
    return groups


def eecu_of(ee, ids):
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
    ap.add_argument("--state", required=True)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0, help="Only the first N not-yet-fetched hectares (cost probe)")
    ap.add_argument("--skip_landsat", action="store_true",
                    help="Only biomass, ET and terrain (Landsat comes from Planetary Computer, consequences_landsat_pc.py); "
                         "output ts_<ST>_nonlandsat.csv")
    a = ap.parse_args()
    import ee
    import pandas as pd
    import naip_common as nc
    nc.init_ee()
    st = a.state.upper()
    s = pd.read_csv(os.path.join(D, f"sample_{st}.csv"), usecols=["id", "x", "y", "block"])
    out = os.path.join(D, f"ts_{st}{'_nonlandsat' if a.skip_landsat else ''}.csv")
    done = set(pd.read_csv(out, usecols=["id"]).id) if os.path.exists(out) else set()
    s = s[~s.id.isin(done)]
    if a.limit:
        s = s.head(a.limit)
    print(f"{st}: {len(done):,} hectares already fetched; fetching {len(s):,}", flush=True)
    groups = build_groups(ee)
    if a.skip_landsat:
        groups = groups[-1:]
    names = [n for g in groups for n in g[0]]
    print(f"{len(names)} bands in {len(groups)} request groups", flush=True)
    proj = ee.Projection("EPSG:5070")
    write_header = not os.path.exists(out)
    fh = open(out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=["id"] + names, extrasaction="ignore")
    if write_header:
        w.writeheader()
    t0, total_eecu, n_done = time.time(), 0.0, 0
    batches = [g for _, blk in s.groupby("block", sort=False) for g in
               (blk.iloc[k:k + a.batch] for k in range(0, len(blk), a.batch))]
    for bi, g in enumerate(batches):
        feats = [ee.Feature(ee.Geometry.Rectangle([x - 50, y - 50, x + 50, y + 50], proj, False), {"id": i})
                 for i, x, y in zip(g.id, g.x, g.y)]
        fc = ee.FeatureCollection(feats)
        region = ee.Geometry.Rectangle([float(g.x.min()) - 100, float(g.y.min()) - 100, float(g.x.max()) + 100,
                                        float(g.y.max()) + 100], proj, False)
        groups = build_groups(ee, region)
        if a.skip_landsat:
            groups = groups[-1:]
        ids, merged, ok = [], {i: {"id": i} for i in g.id}, True
        for gnames, gimg in groups:
            for attempt in range(6):
                try:
                    with ee.data.profiling(ids.append):
                        res = gimg.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=30, crs="EPSG:5070",
                                                 tileScale=4).getInfo()
                    break
                except Exception as e:
                    print(f"  batch {bi} group {gnames[0]} attempt {attempt}: {str(e)[:200]}", flush=True)
                    time.sleep(15 * (attempt + 1))
            else:
                ok = False
                break
            for f in res["features"]:
                merged[f["properties"]["id"]].update(f["properties"])
        if not ok:
            print(f"  batch {bi} skipped after 6 attempts (rerun resumes)", flush=True)
            continue
        for rec in merged.values():
            w.writerow(rec)
        fh.flush()
        e = eecu_of(ee, ids)
        total_eecu += e
        n_done += len(g)
        print(f"  batch {bi + 1}/{len(batches)} ({len(g)} ha, block {g.block.iloc[0]}): {e:.0f} EECU-s; "
              f"total {n_done:,} ha, {total_eecu / 3600:.2f} EECU-h, {time.time() - t0:.0f} s "
              f"({total_eecu / max(n_done, 1):.1f} EECU-s per hectare)", flush=True)
    fh.close()
    print(f"done: {n_done:,} hectares, {total_eecu:,.0f} EECU-s ({total_eecu / 3600:.2f} EECU-h)", flush=True)


if __name__ == "__main__":
    main()
