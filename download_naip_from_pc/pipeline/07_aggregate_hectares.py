#!/usr/bin/env python3
"""
Step 7 (PC) - Count detected dead trees per hectare (100 m cells, EPSG:5070) for a state-year.

Replaces count_dead_trees_per_hectare/count_dead_trees_parallel.py for this pipeline:
  * input = the clipped point files from step 6 (inference/points_clipped/*.gpkg), so the
    overlap between neighbouring NAIP tiles is already removed; points are simply summed
    (the old "first tile to fill a cell wins" rule dropped real trees in cells shared by
    two tiles);
  * the grid is EPSG:5070 snapped to multiples of 100 m (cell = [ix*100, (ix+1)*100) x
    [iy*100, (iy+1)*100)), so every state-year lands on the same cells;
  * output is a GeoTIFF only (no GeoPackage of cells);
  * points are the min_distance 1 peaks (--min_distance 2 counts the md2-flagged ones)
    at the inference threshold (peak 0.35); n_trees_conf50 also
    counts conf >= 0.5, the extra filter the old script applied;
  * covered_frac = share of the cell inside processed quarter-quad cells (tiles with
    clipped points). Below 1 at the edge of the processed area, where the neighbouring
    quarter-quad was not downloaded (e.g. under 10% forest) or not processed yet, so a
    low count there can mean "not imaged", not "no dead trees";
  * forest_frac = NLCD 2008 forest (classes 41/42/43/90) share of the whole cell, from
    the per-state mask in _reference/nlcd2008_forest (30 m, area-averaged to 100 m),
    computed in strips so large states (CA) fit in memory;
  * acq_doy = day of year the NAIP image covering most of the cell was flown (the year
    is the state-year's); a quality flag for leaf-off / early-season flights.
Outputs in <ST_YEAR>/hectares/:
  hectares_<ST>_<YEAR>[_md<d>].tif  (suffix when --min_distance is not 1) bands n_trees, n_trees_conf50, covered_frac, forest_frac,
                                  acq_doy (float32, NaN = cell not covered by any processed tile;
                                  exact per-band min/max/mean/std stored as GDAL statistics)
  hectares_<ST>_<YEAR>_tiles.csv  which tiles were included (with acquisition date)
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_common as pc  # noqa: E402

CELL = 100.0
GRID_CRS = "EPSG:5070"


def qq_polygon_5070(system_index, qq_cell, n=100):
    """The tile's quarter-quad cell (NAD83 lat/lon box) as a polygon in EPSG:5070."""
    import numpy as np
    import shapely
    from pyproj import Transformer
    w, s, e, nn = qq_cell(system_index)
    f = np.linspace(0, 1, n + 1)
    lon = np.concatenate([w + f * (e - w), np.full(n, e), e - f[1:] * (e - w), np.full(n - 1, w)])
    lat = np.concatenate([np.full(n + 1, s), s + f[1:] * (nn - s), np.full(n, nn), nn - f[1:-1] * (nn - s)])
    x, y = Transformer.from_crs("EPSG:4269", GRID_CRS, always_xy=True).transform(lon, lat)
    return shapely.Polygon(np.c_[x, y])


def coverage(poly):
    """Area share of each 100 m cell inside poly -> (ix, iy, frac) arrays (frac > 0 only)."""
    import numpy as np
    import shapely
    minx, miny, maxx, maxy = poly.bounds
    ixs = np.arange(int(np.floor(minx / CELL)), int(np.floor(maxx / CELL)) + 1)
    iys = np.arange(int(np.floor(miny / CELL)), int(np.floor(maxy / CELL)) + 1)
    IX, IY = np.meshgrid(ixs, iys)
    IX, IY = IX.ravel(), IY.ravel()
    boxes = shapely.box(IX * CELL, IY * CELL, (IX + 1) * CELL, (IY + 1) * CELL)
    shapely.prepare(poly)
    inside = shapely.contains(poly, boxes)
    frac = inside.astype(float)
    edge = ~inside & shapely.intersects(poly, boxes)
    frac[edge] = shapely.area(shapely.intersection(boxes[edge], poly)) / (CELL * CELL)
    keep = frac > 0
    return IX[keep], IY[keep], frac[keep]


def forest_fraction(mask_tif, ix0, iy0, nx, ny, rows_per_strip=500):
    """NLCD 2008 forest share per 100 m cell over the grid block starting at (ix0, iy0).

    Done in strips of rows_per_strip cell rows (50 km) so only a strip of the 30 m state
    mask is in memory at a time (a whole-state read of CA would need >10 GB).
    """
    import numpy as np
    out = np.full((ny, nx), np.nan, dtype=np.float32)
    for r0 in range(0, ny, rows_per_strip):
        h = min(rows_per_strip, ny - r0)
        # strip rows r0..r0+h-1 counted from the top -> iy range of the strip
        out[r0:r0 + h] = _forest_fraction_block(mask_tif, ix0, iy0 + ny - r0 - h, nx, h)
    return out


def _forest_fraction_block(mask_tif, ix0, iy0, nx, ny):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.windows import from_bounds
    dst_tr = from_origin(ix0 * CELL, (iy0 + ny) * CELL, CELL, CELL)
    out = np.full((ny, nx), np.nan, dtype=np.float32)
    with rasterio.open(mask_tif) as src:
        l, b, r, t = transform_bounds(GRID_CRS, src.crs, ix0 * CELL, iy0 * CELL,
                                      (ix0 + nx) * CELL, (iy0 + ny) * CELL, densify_pts=21)
        win = from_bounds(l - 300, b - 300, r + 300, t + 300, src.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        m = src.read(1, window=win)
        ind = np.where(m == pc.MASK_NODATA, np.nan, (m == pc.MASK_FOREST).astype(np.float32))
        reproject(ind, out, src_transform=src.window_transform(win), src_crs=src.crs,
                  src_nodata=np.nan, dst_transform=dst_tr, dst_crs=GRID_CRS, dst_nodata=np.nan,
                  resampling=Resampling.average)
    return out


def write_band_stats(dst, arr):
    """Store exact per-band statistics in the GeoTIFF (GDAL STATISTICS_* metadata).

    GIS software otherwise estimates them (sampling, percent-clip stretches), so a display
    range need not match the data. Computed over valid (non-NaN) cells of the full array.
    """
    import numpy as np
    for b in range(arr.shape[0]):
        v = arr[b][np.isfinite(arr[b])]
        if v.size == 0:
            continue
        dst.update_tags(b + 1, STATISTICS_MINIMUM=f"{float(v.min()):.6g}",
                        STATISTICS_MAXIMUM=f"{float(v.max()):.6g}",
                        STATISTICS_MEAN=f"{float(v.mean(dtype=np.float64)):.6g}",
                        STATISTICS_STDDEV=f"{float(v.std(dtype=np.float64)):.6g}",
                        STATISTICS_VALID_PERCENT=f"{100.0 * v.size / arr[b].size:.4g}")


DEFAULT_MIN_DISTANCE = 1   # peak setting counted by default (config min_distance)
LEGACY_MIN_DISTANCE = 2    # what point files without md flag columns were made with


def select_min_distance(g, md, name=""):
    """Keep the points of one peak min_distance setting.

    Point files from 05_inference.py with --also_min_distance hold the union of several
    settings with 0/1 columns md<d>; files from before 2026-11-12 hold only min_distance 2
    peaks, no flags.
    """
    flags = [c for c in g.columns if c.startswith("md") and c[2:].isdigit()]
    col = f"md{md}"
    if col in g.columns:
        return g[g[col] == 1]
    if not flags and md == LEGACY_MIN_DISTANCE:
        return g
    raise SystemExit(f"{name}: no min_distance {md} points (flag columns: {flags or 'none'}); "
                     f"rerun inference for this tile with --also_min_distance {md}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--inference_subdir", default="inference")
    ap.add_argument("--min_distance", type=int, default=DEFAULT_MIN_DISTANCE,
                    help="Count the peaks of this min_distance setting (output gets suffix _md<d> unless 1)")
    a = ap.parse_args()

    import importlib.util
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin

    spec = importlib.util.spec_from_file_location("clip", os.path.join(HERE, "06_clip_points.py"))
    clip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clip)

    st = a.state.upper()
    p = pc.paths(a.root, st, a.year)
    d_pts = os.path.join(p["base"], a.inference_subdir, "points_clipped")
    out_dir = os.path.join(p["base"], "hectares")
    os.makedirs(out_dir, exist_ok=True)
    sfx = "" if a.min_distance == DEFAULT_MIN_DISTANCE else f"_md{a.min_distance}"
    stem = os.path.join(out_dir, f"hectares_{st}_{a.year}{sfx}")
    files = sorted(f for f in os.listdir(d_pts) if f.endswith(".gpkg") and not f.endswith(".part.gpkg"))
    if not files:
        sys.exit(f"No clipped point files in {d_pts}; run step 6 first.")
    print(f"{st} {a.year}: {len(files)} clipped point files; counting min_distance {a.min_distance} peaks", flush=True)

    man = pd.read_csv(p["manifest"], dtype=str).set_index("system_index")
    acq = pd.to_datetime(man["acq_date"])

    t0 = time.time()
    pts_parts, cov_parts, tiles = [], [], []
    n_outside = 0
    for k, fname in enumerate(files, 1):
        sid = fname[:-5]
        cov = coverage(qq_polygon_5070(sid, clip.qq_cell))
        doy = float(acq[sid].dayofyear) if sid in acq.index else np.nan
        cov_parts.append(pd.DataFrame({"ix": cov[0], "iy": cov[1], "covered_frac": cov[2], "acq_doy": doy}))
        g = select_min_distance(gpd.read_file(os.path.join(d_pts, fname)), a.min_distance, fname)
        n = len(g)
        if n:
            g = g.to_crs(GRID_CRS)
            ix = np.floor(g.geometry.x.to_numpy() / CELL).astype(np.int64)
            iy = np.floor(g.geometry.y.to_numpy() / CELL).astype(np.int64)
            conf = g["conf"].to_numpy(dtype=float)
            df = pd.DataFrame({"ix": ix, "iy": iy, "n_trees": 1,
                               "n_trees_conf50": (conf >= 0.5).astype(int), "conf_sum": conf})
            df = df.groupby(["ix", "iy"], as_index=False).sum()
            # every clipped point must fall in a cell this tile covers
            cells = set(zip(cov[0].tolist(), cov[1].tolist()))
            n_outside += int(sum((x, y) not in cells for x, y in zip(df.ix, df.iy)))
            pts_parts.append(df)
        tiles.append({"system_index": sid, "acq_date": str(acq[sid].date()) if sid in acq.index else "",
                      "n_points": n, "covered_ha": round(float(cov[2].sum()), 2)})
        if k % 200 == 0:
            print(f"  {k}/{len(files)} tiles ({time.time() - t0:.0f}s)", flush=True)

    allcov = pd.concat(cov_parts)
    # acquisition day of the tile covering the largest share of each cell
    dom = (allcov.sort_values("covered_frac", ascending=False)
           .drop_duplicates(["ix", "iy"])[["ix", "iy", "acq_doy"]])
    cov = (allcov.drop(columns="acq_doy").groupby(["ix", "iy"], as_index=False).sum()
           .merge(dom, on=["ix", "iy"], how="left"))
    over = (cov.covered_frac > 1 + 1e-6).sum()
    cov["covered_frac"] = cov["covered_frac"].clip(upper=1.0)
    pts = (pd.concat(pts_parts).groupby(["ix", "iy"], as_index=False).sum() if pts_parts
           else pd.DataFrame(columns=["ix", "iy", "n_trees", "n_trees_conf50", "conf_sum"]))
    h = cov.merge(pts, on=["ix", "iy"], how="left")
    for c in ("n_trees", "n_trees_conf50"):
        h[c] = h[c].fillna(0).astype(np.int32)
    h["mean_conf"] = (h["conf_sum"] / h["n_trees"].where(h["n_trees"] > 0)).astype(np.float32)
    h = h.drop(columns="conf_sum")

    # forest fraction on the block of cells spanned by this state-year
    ix0, iy0 = int(h.ix.min()), int(h.iy.min())
    nx, ny = int(h.ix.max()) - ix0 + 1, int(h.iy.max()) - iy0 + 1
    mask = pc.mask_path(a.root, st)
    if os.path.exists(mask):
        ff = forest_fraction(mask, ix0, iy0, nx, ny)
        h["forest_frac"] = ff[(iy0 + ny - 1) - h.iy.to_numpy(), h.ix.to_numpy() - ix0]
    else:
        print(f"WARNING: no NLCD mask at {mask}; forest_frac left empty", flush=True)
        h["forest_frac"] = np.nan
    h["forest_frac"] = h["forest_frac"].astype(np.float32)
    h["covered_frac"] = h["covered_frac"].astype(np.float32)
    h["acq_doy"] = h["acq_doy"].astype(np.float32)

    # Raster (the only cell output; a GeoPackage of 100 m polygons is not needed)
    bands = ["n_trees", "n_trees_conf50", "covered_frac", "forest_frac", "acq_doy"]
    arr = np.full((len(bands), ny, nx), np.nan, dtype=np.float32)
    r, c = (iy0 + ny - 1) - h.iy.to_numpy(), h.ix.to_numpy() - ix0
    for b, name in enumerate(bands):
        arr[b, r, c] = h[name].to_numpy(dtype=np.float32)
    prof = dict(driver="GTiff", width=nx, height=ny, count=len(bands), dtype="float32", nodata=np.nan,
                crs=GRID_CRS, transform=from_origin(ix0 * CELL, (iy0 + ny) * CELL, CELL, CELL),
                compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)
    tmp = stem + ".part.tif"
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(arr)
        dst.descriptions = tuple(bands)
        write_band_stats(dst, arr)
        dst.update_tags(PEAK_MIN_DISTANCE=str(a.min_distance))
    os.replace(tmp, stem + ".tif")
    pd.DataFrame(tiles).to_csv(stem + "_tiles.csv", index=False)

    full = h[h.covered_frac >= 0.999]
    print(f"\nTiles {len(tiles)}; points {int(h.n_trees.sum()):,} (conf>=0.5: {int(h.n_trees_conf50.sum()):,})", flush=True)
    print(f"Cells: {len(h):,} with any coverage, {len(full):,} fully covered; "
          f"covered area {h.covered_frac.sum():,.0f} ha (tiles' cells: {sum(t['covered_ha'] for t in tiles):,.0f} ha)", flush=True)
    print(f"Checks: points outside their tile's cells {n_outside}; cells covered >100% {over}", flush=True)
    if len(full):
        q = full.n_trees.quantile([0.5, 0.9, 0.99]).round(1).tolist()
        print(f"Dead trees per fully covered ha: mean {full.n_trees.mean():.1f}, median/p90/p99 {q}, max {full.n_trees.max()}", flush=True)
        ff = full.forest_frac
        print(f"Forest fraction of fully covered cells: mean {ff.mean():.2f}; cells >=50% forest {int((ff >= 0.5).sum()):,}", flush=True)
    d = h.acq_doy.dropna()
    if len(d):
        dates = (pd.Timestamp(f"{a.year}-01-01") + pd.to_timedelta(d - 1, unit="D")).dt.month.value_counts().sort_index()
        print(f"Cells by acquisition month: {dates.to_dict()}", flush=True)
    print(f"Wrote {stem}.tif and _tiles.csv in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
