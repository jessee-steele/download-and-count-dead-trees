#!/usr/bin/env python3
"""
Consequences pilot, topic 1 (and LST for topic 3): annual summer Landsat time series for the sampled hectares
(consequences_sample.py), read from Microsoft Planetary Computer (no Earth Engine quota).

Same Landsat handling as pipeline step 12 (12_landsat_vi.py): landsat-c2-l2, Tier 1, Landsat 5 / 7 (until 2021) /
8 / 9, scene cloud cover < 90 %, QA_PIXEL bits 0-5 (fill, dilated cloud, cirrus, cloud, shadow, snow) masked,
TM/ETM+ red and NIR harmonised to OLI (Roy et al. 2016), same-platform same-day scenes averaged (one overpass
counts once), nearest-neighbour onto a 10 m EPSG:5070 grid aligned with the 100 m hectare grid.
Per site (8 km cell) and year 1990-2024, window 15 Jun - 15 Sep, per 10 m pixel the MEDIAN over clear overpasses of
  nirv = NDVI * NIR,  savi = 1.5 (NIR - Red) / (NIR + Red + 0.5),  lst = surface temperature (deg C; lwir11 / lwir,
  Collection 2 scale 0.00341802, offset 149.0 K)
then the mean over each sampled hectare's 100 sub-cells; nobs = mean number of clear overpasses per sub-cell,
oli_frac = share of those from Landsat 8/9.

Job array over sites: --task i --n_tasks N processes every N-th site; one CSV per site in
_analysis/consequences/landsat_pc/<ST>/<site>.csv (long: id, year, nirv, savi, lst, nobs, oli_frac), skipped if
present (reruns resume). --merge writes _analysis/consequences/landsat_<ST>.csv.
Run through sbatch (consequences_landsat_pc.sbatch).
"""
import argparse
import datetime as dt
import glob
import importlib.util
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

PIPE = os.path.expanduser("~/download-and-count-dead-trees/download_naip_from_pc/pipeline")
sys.path.insert(0, PIPE)
_spec = importlib.util.spec_from_file_location("step12", os.path.join(PIPE, "12_landsat_vi.py"))
S12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S12)

D = "/scratch/rxv7nr/naip_pc/_analysis/consequences"
YEARS = range(1990, 2025)
SUB, CELL = 10.0, 100.0
K = int(CELL / SUB)
LST_SCALE, LST_OFFSET = 0.00341802, 149.0


def read_scene(item, tr, W, H):
    """nirv, savi, lst (deg C) of one scene on the site grid, NaN where not clear."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    import planetary_computer
    lw = "lwir11" if "lwir11" in item.assets else "lwir"
    out = {}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF", GDAL_HTTP_RETRY_CODES="ALL"):
        for name, nod in (("red", 0), ("nir08", 0), ("qa_pixel", 1), (lw, 0)):
            for attempt in range(S12.READ_TRIES):
                try:
                    href = item.assets[name].href if attempt == 0 else \
                        planetary_computer.sign(item.assets[name].href.split("?")[0])
                    with rasterio.open(href) as s, \
                            WarpedVRT(s, crs="EPSG:5070", transform=tr, width=W, height=H,
                                      resampling=Resampling.nearest, src_nodata=nod, nodata=nod) as v:
                        out[name] = v.read(1)
                    break
                except rasterio.errors.RasterioIOError:
                    if attempt == S12.READ_TRIES - 1:
                        raise
                    time.sleep(10 * (attempt + 1) + 5 * np.random.random())
    qa = out["qa_pixel"]
    r = out["red"].astype(np.float32) * S12.SCALE + S12.OFFSET
    n = out["nir08"].astype(np.float32) * S12.SCALE + S12.OFFSET
    ok = ((qa & S12.QA_MASK) == 0) & (out["red"] > 0) & (out["nir08"] > 0) & (r >= 0) & (r <= 1) & (n >= 0) & (n <= 1)
    if item.properties["platform"] in S12.PRE_OLI:
        (br, ar), (bn, an) = S12.ETM_TO_OLI["red"], S12.ETM_TO_OLI["nir08"]
        r, n = br * r + ar, bn * n + an
    ok &= (n + r) > 0
    lst = np.where(out[lw] > 0, out[lw].astype(np.float32) * LST_SCALE + LST_OFFSET - 273.15, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        nirv = np.where(ok, (n - r) / (n + r) * n, np.nan).astype(np.float32)
        savi = np.where(ok, 1.5 * (n - r) / (n + r + 0.5), np.nan).astype(np.float32)
        lst = np.where(ok, lst, np.nan).astype(np.float32)
    return nirv, savi, lst


def search_all(bbox_ll):
    """All Tier-1 scenes over bbox in 15 Jun - 15 Sep of every year (one STAC search per decade)."""
    items = []
    for y0 in range(YEARS[0], YEARS[-1] + 1, 10):
        y1 = min(y0 + 9, YEARS[-1])
        items += [it for it in S12.search(bbox_ll, f"{y0}-06-15", f"{y1}-09-15")
                  if (it.datetime.month, it.datetime.day) >= (6, 15) and (it.datetime.month, it.datetime.day) <= (9, 15)]
    return items


def process_site(site, g, out_csv, threads):
    import pandas as pd
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    X0, Y0 = np.floor(g.x.min() / CELL) * CELL, np.floor(g.y.min() / CELL) * CELL
    X1, Y1 = np.ceil(g.x.max() / CELL) * CELL + CELL, np.ceil(g.y.max() / CELL) * CELL + CELL
    W, H = int(round((X1 - X0) / SUB)), int(round((Y1 - Y0) / SUB))
    tr = from_origin(X0, Y1, SUB, SUB)
    bb = transform_bounds("EPSG:5070", "EPSG:4326", X0, Y0, X1, Y1, densify_pts=21)
    items = search_all((bb[0] - 0.01, bb[1] - 0.01, bb[2] + 0.01, bb[3] + 0.01))
    groups = {}
    for it in items:
        groups.setdefault((it.properties["platform"], it.datetime.date()), []).append(it)
    # hectare cells of the sampled hectares on the site grid (row/col of the 100 m block)
    hr = ((Y1 - g.y.to_numpy() - CELL / 2) // CELL).astype(int)
    hc = ((g.x.to_numpy() - X0 - CELL / 2) // CELL).astype(int)
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        for y in YEARS:
            keys = sorted(k for k in groups if k[1].year == y)
            futs = {k: [ex.submit(read_scene, it, tr, W, H) for it in groups[k]] for k in keys}
            obs = []
            for k in keys:
                arrs = []
                for f in futs[k]:
                    try:
                        arrs.append(f.result())
                    except Exception:
                        pass
                if not arrs:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    obs.append((np.nanmean(np.stack([a[0] for a in arrs]), 0), np.nanmean(np.stack([a[1] for a in arrs]), 0),
                                np.nanmean(np.stack([a[2] for a in arrs]), 0), k[0] in S12.OLI))
            if obs:
                nv = np.stack([o[0] for o in obs]); sv = np.stack([o[1] for o in obs]); lv = np.stack([o[2] for o in obs])
                fin = np.isfinite(nv)
                isoli = np.array([o[3] for o in obs])[:, None, None]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = [np.nanmedian(nv, 0), np.nanmedian(sv, 0), np.nanmedian(lv, 0)]
                nobs = fin.sum(0).astype(np.float32)
                olif = np.where(nobs > 0, (fin & isoli).sum(0) / np.maximum(nobs, 1), np.nan)
            else:
                med = [np.full((H, W), np.nan, np.float32)] * 3
                nobs = np.zeros((H, W), np.float32); olif = np.full((H, W), np.nan)
            blk = lambda a: a.reshape(H // K, K, W // K, K)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                hv = [np.nanmean(blk(m), axis=(1, 3))[hr, hc] for m in med]
                hn = blk(nobs).mean(axis=(1, 3))[hr, hc]
                ho = np.nanmean(blk(olif), axis=(1, 3))[hr, hc]
            rows.append(pd.DataFrame(dict(id=g.id.to_numpy(), year=y, nirv=hv[0], savi=hv[1], lst=hv[2], nobs=hn,
                                          oli_frac=ho)))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out_csv + ".part", index=False, float_format="%.5g")
    os.replace(out_csv + ".part", out_csv)
    return len(items), time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit_sites", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    import pandas as pd
    st = a.state.upper()
    od = os.path.join(D, "landsat_pc", st)
    os.makedirs(od, exist_ok=True)
    if a.merge:
        fs = sorted(glob.glob(os.path.join(od, "*.csv")))
        df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        out = os.path.join(D, f"landsat_{st}.csv")
        df.to_csv(out, index=False, float_format="%.5g")
        s = pd.read_csv(os.path.join(D, f"sample_{st}.csv"), usecols=["id", "block"])
        print(f"{st}: {len(fs)} of {s.block.nunique()} sites, {df.id.nunique():,} of {len(s):,} hectares, "
              f"{len(df):,} rows; NIRv present {df.nirv.notna().mean():.1%} -> {out}")
        return
    s = pd.read_csv(os.path.join(D, f"sample_{st}.csv"), usecols=["id", "x", "y", "block"])
    sites = sorted(s.block.unique())[a.task::a.n_tasks]
    if a.limit_sites:
        sites = sites[:a.limit_sites]
    print(f"{st} task {a.task}/{a.n_tasks}: {len(sites)} sites", flush=True)
    for site in sites:
        out = os.path.join(od, f"{site}.csv")
        if os.path.exists(out):
            continue
        g = s[s.block == site]
        try:
            n_items, secs = process_site(site, g, out, a.threads)
            print(f"  site {site}: {len(g)} ha, {n_items} scenes, {secs:.0f} s", flush=True)
        except Exception as e:
            print(f"  site {site} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)


if __name__ == "__main__":
    main()
