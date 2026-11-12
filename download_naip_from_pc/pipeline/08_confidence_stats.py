#!/usr/bin/env python3
"""
Step 8 (PC) - Per-hectare summary statistics of detection confidence, for a state-year.

DRAFT (2026-11-11): written before the full run; test on a finished state-year first.

Run after steps 5-7 are complete for the state-year (it needs the hectare GeoTIFF from
step 7, whose grid it copies exactly). For every 100 m cell (EPSG:5070, snapped to
multiples of 100 m, same cells as step 7) it summarises the "conf" value of the clipped
points (inference/points_clipped/*.gpkg) that fall in it. Points are assigned to cells
with the same code as step 7, and the point count per cell is checked against step 7's
n_trees band.

Output: <ST_YEAR>/hectares/conf_stats_<ST>_<YEAR>.tif, float32, same width/height/
transform as hectares_<ST>_<YEAR>.tif, one band per statistic:
    n       number of points (0 = imaged, no detections; NaN = not covered)
    mean, std (population, ddof=0), min, p10, p25, median, p75, p90, max
    (NaN where n == 0). Percentiles use linear interpolation (numpy's default).

Memory: one int64 cell key + one float32 conf per point plus a sort index, roughly
24 bytes per point (CA 2022, ~60 M points: ~1.5 GB).
"""

import argparse
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_common as pc  # noqa: E402

STATS = ["n", "mean", "std", "min", "p10", "p25", "median", "p75", "p90", "max"]
QUANTILES = {"p10": 0.10, "p25": 0.25, "median": 0.50, "p75": 0.75, "p90": 0.90}


def load_step7():
    spec = importlib.util.spec_from_file_location("hect", os.path.join(HERE, "07_aggregate_hectares.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def grouped_stats(keys, values):
    """Statistics of values grouped by integer keys.

    Sorts once by (key, value); then every group is a contiguous run of sorted values,
    so min/max/percentiles are direct lookups and sums come from np.add.reduceat.
    Returns (unique_keys, {stat: array}) with arrays aligned to unique_keys.
    """
    import numpy as np
    order = np.lexsort((values, keys))           # by key, then by value within each key
    k = keys[order]
    v = values[order].astype(np.float64)
    del order
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    n = np.diff(np.r_[starts, len(k)])
    s1 = np.add.reduceat(v, starts)
    s2 = np.add.reduceat(v * v, starts)
    mean = s1 / n
    out = {"n": n.astype(np.float64), "mean": mean,
           "std": np.sqrt(np.maximum(s2 / n - mean * mean, 0.0)),
           "min": v[starts], "max": v[starts + n - 1]}
    for name, q in QUANTILES.items():
        pos = starts + q * (n - 1)                # linear interpolation, as np.quantile
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, starts + n - 1)
        out[name] = v[lo] + (v[hi] - v[lo]) * (pos - lo)
    return k[starts], out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--inference_subdir", default="inference")
    ap.add_argument("--min_distance", type=int, default=1, help="Peak setting to summarise (as step 7)")
    a = ap.parse_args()

    import numpy as np
    import geopandas as gpd
    import rasterio

    h7 = load_step7()
    CELL, GRID_CRS = h7.CELL, h7.GRID_CRS
    st = a.state.upper()
    p = pc.paths(a.root, st, a.year)
    d_pts = os.path.join(p["base"], a.inference_subdir, "points_clipped")
    sfx = "" if a.min_distance == h7.DEFAULT_MIN_DISTANCE else f"_md{a.min_distance}"
    hect_tif = os.path.join(p["base"], "hectares", f"hectares_{st}_{a.year}{sfx}.tif")
    out_tif = os.path.join(p["base"], "hectares", f"conf_stats_{st}_{a.year}{sfx}.tif")
    if not os.path.exists(hect_tif):
        sys.exit(f"No hectare GeoTIFF at {hect_tif}; run step 7 first.")

    with rasterio.open(hect_tif) as src:
        prof = src.profile.copy()
        tr, W, H = src.transform, src.width, src.height
        bands = list(src.descriptions)
        n_trees = src.read(bands.index("n_trees") + 1)
        covered = src.read(bands.index("covered_frac") + 1)
    ix0 = int(round(tr.c / CELL))
    iy_top = int(round(tr.f / CELL)) - 1          # iy of the top row of cells

    files = sorted(f for f in os.listdir(d_pts) if f.endswith(".gpkg") and not f.endswith(".part.gpkg"))
    print(f"{st} {a.year}: {len(files)} clipped point files; grid {W} x {H} cells from {hect_tif}", flush=True)

    # Gather (cell key, conf) for every point; key = row * W + col in the hectare raster
    t0 = time.time()
    keys, confs = [], []
    n_pts = n_off = 0
    for k, fname in enumerate(files, 1):
        g = h7.select_min_distance(gpd.read_file(os.path.join(d_pts, fname)), a.min_distance, fname)
        if len(g):
            g = g.to_crs(GRID_CRS)
            ix = np.floor(g.geometry.x.to_numpy() / CELL).astype(np.int64)   # same as step 7
            iy = np.floor(g.geometry.y.to_numpy() / CELL).astype(np.int64)
            col, row = ix - ix0, iy_top - iy
            ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
            n_off += int((~ok).sum())
            keys.append(row[ok] * W + col[ok])
            confs.append(g["conf"].to_numpy(dtype=np.float32)[ok])
            n_pts += len(g)
        if k % 500 == 0:
            print(f"  read {k}/{len(files)} files, {n_pts:,} points ({time.time() - t0:.0f}s)", flush=True)
    keys = np.concatenate(keys) if keys else np.empty(0, np.int64)
    confs = np.concatenate(confs) if confs else np.empty(0, np.float32)
    print(f"{n_pts:,} points read in {time.time() - t0:.0f}s; {n_off} outside the hectare grid", flush=True)

    t1 = time.time()
    ukeys, stats = grouped_stats(keys, confs)
    del keys, confs
    print(f"Statistics for {len(ukeys):,} cells in {time.time() - t1:.0f}s", flush=True)

    # Rasterise onto the hectare grid: covered cells start at n = 0, other stats NaN
    rows, cols = ukeys // W, ukeys % W
    arr = np.full((len(STATS), H, W), np.nan, dtype=np.float32)
    arr[0][~np.isnan(covered)] = 0
    for b, name in enumerate(STATS):
        arr[b, rows, cols] = stats[name].astype(np.float32)

    # Consistency with step 7
    diff = np.nan_to_num(arr[0]) != np.nan_to_num(n_trees)
    print(f"Check vs step 7 n_trees: {int(diff.sum())} cells differ "
          f"(points {int(np.nansum(arr[0])):,} here vs {int(np.nansum(n_trees)):,} in step 7)", flush=True)

    prof.update(count=len(STATS), dtype="float32", nodata=np.nan, compress="deflate", predictor=3,
                tiled=True, blockxsize=256, blockysize=256)
    tmp = out_tif[:-4] + ".part.tif"
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(arr)
        dst.descriptions = tuple(STATS)
        h7.write_band_stats(dst, arr)
    os.replace(tmp, out_tif)

    m = stats["mean"]
    print(f"Cells with points: {len(ukeys):,}; mean conf across cells: median {np.median(m):.3f}, "
          f"p10-p90 {np.percentile(m, 10):.3f}-{np.percentile(m, 90):.3f}", flush=True)
    print(f"Wrote {out_tif} ({len(STATS)} bands: {', '.join(STATS)}) in {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if diff.any() or n_off else 0)


if __name__ == "__main__":
    main()
