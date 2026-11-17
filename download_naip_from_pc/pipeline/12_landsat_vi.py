#!/usr/bin/env python3
"""
Step 12 (PC) - Landsat NIRv and SAVI per hectare, matched to each NAIP tile.

Source: Planetary Computer `landsat-c2-l2` (Collection 2 Level-2 surface reflectance; Landsat
5, 7, 8, 9; Tier 1 only), assets red, nir08 (reflectance = DN * 0.0000275 - 0.2, valid 0..1)
and qa_pixel (USGS CFMask flags). An observation is masked where qa_pixel has fill, dilated
cloud, cirrus, cloud, cloud shadow or snow set (bits 0-5).
Sensor harmonisation: TM (L5) and ETM+ (L7) red and NIR surface reflectance are converted to
OLI-equivalent before the indices (Roy et al. 2016, Remote Sens. Environ. 185:57-70, Table 2,
OLS surface-reflectance coefficients: OLI = a + b * ETM+; red a 0.0061 b 0.9047, NIR a 0.0412
b 0.8462; applied to TM as well, as is common). Landsat 7 is not used from 2022 on (orbit
drift and lowering; L8 + L9 give enough looks); for 2017-2021 its share is in oli_frac_*.

Per pixel and observation:
  NIRv = NDVI * NIR = (NIR - Red) / (NIR + Red) * NIR          (Badgley et al. 2017)
  SAVI = (1 + L) * (NIR - Red) / (NIR + Red + L), L = 0.5      (Huete 1988)
Two composites per NAIP tile (per-pixel MEDIAN over clear observations):
  matched  observations within +-16 days of the tile's NAIP acquisition date (manifest
           acq_date); where a pixel has none, +-32 days ("widened")
  summer   observations 1 July - 31 August of the NAIP year
Scenes of the same platform and date (overlapping WRS rows) are averaged first, so one
overpass counts once. A scene that cannot be read after READ_TRIES attempts is left out of
that tile and listed in the ledger message ("unreadable scenes skipped").

Grid: each scene is read (nearest neighbour) onto a 10 m EPSG:5070 grid aligned with the
100 m hectare grid of step 7, restricted to the tile's own quarter-quad cell (like the
clipped points), so a hectare on a QQ line is shared between its two tiles. 10 m sub-cells
are averaged to 100 m (an area-weighted average of the 30 m pixels).

Mode --chunk N (job array; same chunks as download/inference): writes, per tile,
<ST_YEAR>/landsat_vi/tiles/<system_index>.npz with per-hectare sums and counts, and a ledger.
Mode --merge: combines all tile files into <ST_YEAR>/landsat_vi/landsat_vi_<ST>_<YEAR>.tif on
the same grid (transform, size) as hectares/hectares_<ST>_<YEAR>.tif, bands:
  nirv_matched, savi_matched, nirv_summer, savi_summer   (NaN where no clear observation)
  valid_frac_matched, valid_frac_summer   share of the cell's imaged area with a value
  n_clear_matched, n_clear_summer        mean number of clear observations per pixel
  mean_dt_days                            mean |observation date - NAIP date| of the matched obs
  widened_frac                            share of the matched values that needed +-32 days
  oli_frac_matched, oli_frac_summer       share of the clear observations behind each value that
                                          came from OLI (Landsat 8/9) rather than TM/ETM+
  n_tiles                                 number of NAIP tiles contributing (2 on QQ lines: the
                                          cell is the area-weighted mean of both tiles' parts,
                                          each matched to its own NAIP date)
"""
import argparse
import csv
import datetime as dt
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_common as pc  # noqa: E402

COLLECTION = "landsat-c2-l2"
PLATFORMS = ["landsat-5", "landsat-7", "landsat-8", "landsat-9"]
QA_MASK = 0b111111          # fill, dilated cloud, cirrus, cloud, shadow, snow
SCALE, OFFSET = 0.0000275, -0.2
ETM_TO_OLI = {"red": (0.9047, 0.0061), "nir08": (0.8462, 0.0412)}   # Roy et al. 2016, SR OLS: OLI = b*x + a
PRE_OLI = ("landsat-5", "landsat-7")
OLI = ("landsat-8", "landsat-9")
L7_LAST = dt.date(2021, 12, 31)       # Landsat 7 used up to this date
L_SAVI = 0.5
WIN, WIN_WIDE = 16, 32
SUB = 10.0                  # sub-cell size (m)
CELL = 100.0
K = int(CELL / SUB)
READ_TRIES = 6                # attempts per asset read (storage throttling)
BAD_SCENES = set()            # scenes that failed all retries in this process: skipped at once afterwards
MAX_CLOUD = 90              # scene cloud cover filter (%), drops fully cloudy scenes only
FIELDS = ["nirv_m", "savi_m", "nirv_s", "savi_s"]
LEDGER_FIELDS = ["time", "system_index", "status", "n_items_matched", "n_items_summer", "n_cells", "seconds", "message"]


def qq_geometry_5070(sid, clip):
    """QQ cell as a GeoJSON polygon in EPSG:5070 (edges densified) and its lon/lat bbox."""
    import numpy as np
    from rasterio.warp import transform
    w, s, e, n = clip.qq_cell(sid)
    f = np.linspace(0, 1, 101)
    lon = np.concatenate([w + f * (e - w), np.full(100, e), e - f[1:] * (e - w), np.full(99, w)])
    lat = np.concatenate([np.full(101, s), s + f[1:] * (n - s), np.full(100, n), n - f[1:-1] * (n - s)])
    x, y = transform("EPSG:4269", "EPSG:5070", lon.tolist(), lat.tolist())
    ring = list(zip(x, y)) + [(x[0], y[0])]
    return {"type": "Polygon", "coordinates": [ring]}, (w, s, e, n), (min(x), min(y), max(x), max(y))


def search(bbox_ll, start, end):
    import planetary_computer
    import pystac_client
    for attempt in range(5):
        try:
            cat = pystac_client.Client.open(pc.STAC_URL, modifier=planetary_computer.sign_inplace)
            items = cat.search(collections=[COLLECTION], bbox=bbox_ll, datetime=f"{start}/{end}",
                               query={"platform": {"in": PLATFORMS}, "eo:cloud_cover": {"lt": MAX_CLOUD},
                                      "landsat:collection_category": {"eq": "T1"}}).item_collection()
            return [it for it in items
                    if not (it.properties["platform"] == "landsat-7" and it.datetime.date() > L7_LAST)]
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def read_item(item, dst_tr, W, H):
    """red, nir, qa of one scene on the 10 m EPSG:5070 grid -> (nirv, savi) float32, NaN masked."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    import planetary_computer
    if item.id in BAD_SCENES:
        raise rasterio.errors.RasterioIOError(f"{item.id} already unreadable in this task")
    out = {}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF", GDAL_HTTP_RETRY_CODES="ALL"):
        for name, nod in (("red", 0), ("nir08", 0), ("qa_pixel", 1)):
            # The storage sometimes answers with an error page under load (rasterio then reports
            # "not recognized as being in a supported file format" or "Read failed"): retry with
            # back-off and a freshly signed URL.
            for attempt in range(READ_TRIES):
                try:
                    href = item.assets[name].href if attempt == 0 else \
                        planetary_computer.sign(item.assets[name].href.split("?")[0])
                    with rasterio.open(href) as s, \
                            WarpedVRT(s, crs="EPSG:5070", transform=dst_tr, width=W, height=H,
                                      resampling=Resampling.nearest, src_nodata=nod, nodata=nod) as v:
                        out[name] = v.read(1)
                    break
                except rasterio.errors.RasterioIOError:
                    if attempt == READ_TRIES - 1:
                        BAD_SCENES.add(item.id)
                        raise
                    time.sleep(10 * (attempt + 1) + 5 * np.random.random())
    qa = out["qa_pixel"]
    r = out["red"].astype(np.float32) * SCALE + OFFSET
    n = out["nir08"].astype(np.float32) * SCALE + OFFSET
    ok = ((qa & QA_MASK) == 0) & (out["red"] > 0) & (out["nir08"] > 0) & (r >= 0) & (r <= 1) & (n >= 0) & (n <= 1)
    if item.properties["platform"] in PRE_OLI:          # TM / ETM+ -> OLI-equivalent reflectance
        (br, ar), (bn, an) = ETM_TO_OLI["red"], ETM_TO_OLI["nir08"]
        r, n = br * r + ar, bn * n + an
    ok &= (n + r) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        nirv = np.where(ok, (n - r) / (n + r) * n, np.nan).astype(np.float32)
        savi = np.where(ok, (1 + L_SAVI) * (n - r) / (n + r + L_SAVI), np.nan).astype(np.float32)
    return nirv, savi


def process_tile(sid, acq_date, out_path, clip, threads):
    import warnings
    import numpy as np
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    geom, bbox_ll, (x0, y0, x1, y1) = qq_geometry_5070(sid, clip)
    X0, Y0 = np.floor(x0 / CELL) * CELL, np.floor(y0 / CELL) * CELL
    X1, Y1 = np.ceil(x1 / CELL) * CELL, np.ceil(y1 / CELL) * CELL
    W, H = int(round((X1 - X0) / SUB)), int(round((Y1 - Y0) / SUB))
    tr = from_origin(X0, Y1, SUB, SUB)
    inside = ~geometry_mask([geom], out_shape=(H, W), transform=tr, all_touched=False)
    d0 = acq_date
    yr = d0.year
    pad = 0.01
    bb = (bbox_ll[0] - pad, bbox_ll[1] - pad, bbox_ll[2] + pad, bbox_ll[3] + pad)
    it_m = search(bb, (d0 - dt.timedelta(days=WIN_WIDE)).isoformat(), (d0 + dt.timedelta(days=WIN_WIDE)).isoformat())
    it_s = search(bb, f"{yr}-07-01", f"{yr}-08-31")
    items = {it.id: it for it in it_m + it_s}
    # group overpasses: same platform and date
    groups = {}
    for it in items.values():
        d = it.datetime.date()
        groups.setdefault((it.properties["platform"], d), []).append(it)
    keys = sorted(groups)
    with ThreadPoolExecutor(threads) as ex:
        reads = {it.id: f for it, f in ((it, ex.submit(read_item, it, tr, W, H)) for g in keys for it in groups[g])}
        obs = []
        skipped = []
        for g in keys:
            arrs = []
            for it in groups[g]:
                try:
                    arrs.append(reads[it.id].result())
                except Exception as e:      # unreadable scene after all retries: leave it out, record it
                    skipped.append(f"{it.id} ({type(e).__name__})")
            if not arrs:
                continue
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                nv = np.nanmean(np.stack([a[0] for a in arrs]), axis=0)
                sv = np.nanmean(np.stack([a[1] for a in arrs]), axis=0)
            obs.append((g[1], nv, sv, g[0] in OLI))
    shape = (H, W)

    def composite(sel):
        """median NIRv, median SAVI, n clear, share of the clear obs from OLI (per pixel)."""
        if not sel:
            nan = np.full(shape, np.nan, np.float32)
            return nan, nan, np.zeros(shape, np.int16), nan
        nv = np.stack([obs[i][1] for i in sel])
        sv = np.stack([obs[i][2] for i in sel])
        fin = np.isfinite(nv)
        isoli = np.array([obs[i][3] for i in sel])[:, None, None]
        nfin = fin.sum(0)
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            return (np.nanmedian(nv, 0), np.nanmedian(sv, 0), nfin.astype(np.int16),
                    np.where(nfin > 0, (fin & isoli).sum(0) / nfin, np.nan).astype(np.float32))

    dts = np.array([(o[0] - d0).days for o in obs]) if obs else np.array([])
    s16 = [i for i, d in enumerate(dts) if abs(d) <= WIN]
    s32 = [i for i, d in enumerate(dts) if abs(d) <= WIN_WIDE]
    ssum = [i for i, o in enumerate(obs) if dt.date(yr, 7, 1) <= o[0] <= dt.date(yr, 8, 31)]
    n16, s16v, c16, o16 = composite(s16)
    n32, s32v, c32, o32 = composite(s32)
    widened = (c16 == 0) & (c32 > 0)
    nirv_m = np.where(widened, n32, n16)
    savi_m = np.where(widened, s32v, s16v)
    ncl_m = np.where(widened, c32, c16)
    oli_m = np.where(widened, o32, o16)
    # mean |dt| over the observations actually used per pixel
    def mean_dt(sel):
        if not sel:
            return np.full(shape, np.nan, np.float32)
        fin = np.stack([np.isfinite(obs[i][1]) for i in sel])
        w = np.abs(dts[sel]).astype(np.float32)[:, None, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (fin * w).sum(0) / fin.sum(0)
    mdt = np.where(widened, mean_dt(s32), mean_dt(s16))
    nirv_s, savi_s, ncl_s, oli_s = composite(ssum)

    # aggregate 10 m -> 100 m, inside the QQ cell only
    def bs(a):
        return a.reshape(H // K, K, W // K, K).sum(axis=(1, 3))
    ins = inside.astype(np.float32)
    rec = {"inside": bs(ins)}
    for name, a in (("nirv_m", nirv_m), ("savi_m", savi_m), ("nirv_s", nirv_s), ("savi_s", savi_s)):
        ok = inside & np.isfinite(a)
        rec[name + "_sum"] = bs(np.where(ok, a, 0).astype(np.float64))
        rec[name + "_n"] = bs(ok.astype(np.float32))
    okm = inside & np.isfinite(nirv_m)
    rec["ncl_m_sum"] = bs(np.where(inside, ncl_m, 0).astype(np.float32))
    rec["ncl_s_sum"] = bs(np.where(inside, ncl_s, 0).astype(np.float32))
    rec["dt_sum"] = bs(np.where(okm, mdt, 0).astype(np.float64))
    rec["wid_n"] = bs((okm & widened).astype(np.float32))
    rec["oli_m_sum"] = bs(np.where(okm, oli_m, 0).astype(np.float32))
    oks = inside & np.isfinite(nirv_s)
    rec["oli_s_sum"] = bs(np.where(oks, oli_s, 0).astype(np.float32))
    keep = rec["inside"] > 0
    rr, cc = np.nonzero(keep)
    ix = (X0 / CELL + cc).astype(np.int64)
    iy = (Y1 / CELL - 1 - rr).astype(np.int64)
    np.savez_compressed(out_path + ".part.npz", ix=ix, iy=iy, **{k: v[keep] for k, v in rec.items()})
    os.replace(out_path + ".part.npz", out_path)
    return len(s32), len(ssum), int(keep.sum()), skipped


def run_chunk(a):
    import importlib.machinery
    import pandas as pd
    clip = importlib.machinery.SourceFileLoader("clip06", os.path.join(HERE, "06_clip_points.py")).load_module()
    p = pc.paths(a.root, a.state.upper(), a.year)
    base = os.path.join(p["base"], "landsat_vi")
    d_tiles, d_led = os.path.join(base, "tiles"), os.path.join(base, "ledger")
    os.makedirs(d_tiles, exist_ok=True)
    os.makedirs(d_led, exist_ok=True)
    todo = pc.load_download_list(p["manifest"])
    if a.tiles:
        rows = todo[todo["system_index"].isin([t.strip() for t in a.tiles.split(",")])]
    else:
        rows = todo.iloc[a.chunk * a.chunk_size:(a.chunk + 1) * a.chunk_size]
    if a.limit:
        rows = rows.head(a.limit)
    led = os.path.join(d_led, "tiles.csv" if a.tiles else f"chunk_{a.chunk:05d}.csv")
    n_ok = n_fail = n_skip = 0
    for k, r in enumerate(rows.itertuples(index=False), 1):
        sid = r.system_index
        out = os.path.join(d_tiles, f"{sid}.npz")
        if os.path.exists(out):
            n_skip += 1
            continue
        t0 = time.time()
        row = {"time": pc.now_utc(), "system_index": sid}
        try:
            d0 = pd.Timestamp(r.acq_date).date()
            nm, ns, nc, skipped = process_tile(sid, d0, out, clip, a.threads)
            row.update(status="done", n_items_matched=nm, n_items_summer=ns, n_cells=nc,
                       seconds=round(time.time() - t0, 1),
                       message="ok" if not skipped else ("ok; unreadable scenes skipped: " + "; ".join(skipped))[:500])
            n_ok += 1
            print(f"[{k}/{len(rows)}] {sid} ok: {nm} overpasses within +-{WIN_WIDE} d, {ns} in Jul-Aug, "
                  f"{nc} cells, {time.time() - t0:.0f}s" + (f"; SKIPPED unreadable: {skipped}" if skipped else ""), flush=True)
        except Exception as e:
            row.update(status="failed", seconds=round(time.time() - t0, 1), message=f"{type(e).__name__}: {e}"[:500])
            n_fail += 1
            print(f"[{k}/{len(rows)}] {sid} FAILED: {type(e).__name__}: {e}", flush=True)
        new = not os.path.exists(led)
        with open(led, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
            if new:
                w.writeheader()
            w.writerow({kk: row.get(kk, "") for kk in LEDGER_FIELDS})
    print(f"done: {n_ok} tiles, {n_skip} already done, {n_fail} failed", flush=True)
    sys.exit(1 if n_fail else 0)


def run_merge(a):
    import glob
    import numpy as np
    import rasterio
    st = a.state.upper()
    p = pc.paths(a.root, st, a.year)
    base = os.path.join(p["base"], "landsat_vi")
    tmpl = os.path.join(p["base"], "hectares", f"hectares_{st}_{a.year}.tif")
    files = sorted(glob.glob(os.path.join(base, "tiles", "*.npz")))
    n_man = len(pc.load_download_list(p["manifest"]))
    print(f"{st} {a.year}: {len(files)} tile files (manifest {n_man}); template {tmpl}", flush=True)
    with rasterio.open(tmpl) as t:
        prof = t.profile.copy()
        tr, Wd, Hd = t.transform, t.width, t.height
    ix0 = int(round(tr.c / CELL))
    iyt = int(round(tr.f / CELL))           # top edge in cells; row = iyt - 1 - iy
    keys = ["inside", "nirv_m_sum", "nirv_m_n", "savi_m_sum", "savi_m_n", "nirv_s_sum", "nirv_s_n",
            "savi_s_sum", "savi_s_n", "ncl_m_sum", "ncl_s_sum", "dt_sum", "wid_n", "oli_m_sum", "oli_s_sum"]
    acc = {k: np.zeros(Hd * Wd) for k in keys}
    acc["n_tiles"] = np.zeros(Hd * Wd)
    outside = 0
    for f in files:
        z = np.load(f)
        r = iyt - 1 - z["iy"]
        c = z["ix"] - ix0
        ok = (r >= 0) & (r < Hd) & (c >= 0) & (c < Wd)
        outside += int((~ok).sum())
        lin = r[ok] * Wd + c[ok]
        for k in keys:
            np.add.at(acc[k], lin, z[k][ok])
        np.add.at(acc["n_tiles"], lin, 1.0)
    A = {k: v.reshape(Hd, Wd) for k, v in acc.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        ins = A["inside"]
        bands = {
            "nirv_matched": A["nirv_m_sum"] / A["nirv_m_n"], "savi_matched": A["savi_m_sum"] / A["savi_m_n"],
            "nirv_summer": A["nirv_s_sum"] / A["nirv_s_n"], "savi_summer": A["savi_s_sum"] / A["savi_s_n"],
            "valid_frac_matched": A["nirv_m_n"] / ins, "valid_frac_summer": A["nirv_s_n"] / ins,
            "n_clear_matched": A["ncl_m_sum"] / ins, "n_clear_summer": A["ncl_s_sum"] / ins,
            "mean_dt_days": A["dt_sum"] / A["nirv_m_n"], "widened_frac": A["wid_n"] / A["nirv_m_n"],
            "oli_frac_matched": A["oli_m_sum"] / A["nirv_m_n"], "oli_frac_summer": A["oli_s_sum"] / A["nirv_s_n"],
            "n_tiles": A["n_tiles"],
        }
    names = list(bands)
    arr = np.full((len(names), Hd, Wd), np.nan, np.float32)
    for i, k in enumerate(names):
        v = bands[k]
        arr[i] = np.where((ins > 0) & np.isfinite(v), v, np.nan)
    out = os.path.join(base, f"landsat_vi_{st}_{a.year}.tif")
    prof.update(count=len(names), dtype="float32", nodata=np.nan)
    with rasterio.open(out + ".part.tif", "w", **prof) as dst:
        dst.write(arr)
        dst.descriptions = tuple(names)
        for b in range(len(names)):
            v = arr[b][np.isfinite(arr[b])]
            if v.size:
                dst.update_tags(b + 1, STATISTICS_MINIMUM=f"{v.min():.6g}", STATISTICS_MAXIMUM=f"{v.max():.6g}",
                                STATISTICS_MEAN=f"{v.mean(dtype=np.float64):.6g}",
                                STATISTICS_STDDEV=f"{v.std(dtype=np.float64):.6g}",
                                STATISTICS_VALID_PERCENT=f"{100.0 * v.size / arr[b].size:.4g}")
        dst.update_tags(SOURCE=COLLECTION, PLATFORMS=",".join(PLATFORMS), TIER="T1", QA_MASK_BITS="0-5",
                        WINDOW_DAYS=f"+-{WIN} (widened +-{WIN_WIDE})", SUMMER="Jul 1 - Aug 31", L_SAVI=str(L_SAVI),
                        NIRV="NDVI*NIR", COMPOSITE="per-pixel median of clear overpasses",
                        HARMONIZATION="TM/ETM+ red,NIR -> OLI (Roy et al. 2016 SR OLS)", L7_USED_UNTIL=str(L7_LAST))
    os.replace(out + ".part.tif", out)
    has = np.isfinite(arr[0])
    print(f"cells with matched NIRv {has.sum():,}; cells outside the template {outside}", flush=True)
    for i, k in enumerate(names):
        v = arr[i][np.isfinite(arr[i])]
        if v.size:
            print(f"  {k:20s} mean {v.mean():8.4f}  p10/p50/p90 {np.round(np.percentile(v, [10, 50, 90]), 4)}", flush=True)
    print(f"Wrote {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--chunk", type=int, default=-1)
    ap.add_argument("--chunk_size", type=int, default=40)
    ap.add_argument("--tiles", default="", help="Comma list of system_index instead of a chunk")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8, help="Parallel scene reads per tile")
    ap.add_argument("--merge", action="store_true", help="Combine tile files into the state-year GeoTIFF")
    a = ap.parse_args()
    if a.merge:
        run_merge(a)
    elif a.chunk >= 0 or a.tiles:
        run_chunk(a)
    else:
        sys.exit("Give --chunk N, --tiles ..., or --merge")


if __name__ == "__main__":
    main()
