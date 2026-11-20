#!/usr/bin/env python3
"""
Step 8 (PC) - Per-hectare statistics of detection confidence ("conf" of the md1 points).

Points are the clipped points of step 6 (inference/points_clipped/*.gpkg, min_distance 1 by
default, as step 7) and are assigned to 100 m cells exactly as step 7 does (EPSG:5070,
floor(x / 100), floor(y / 100)). Statistics are exact: the points are sorted once by
(cell, conf), so medians/percentiles are read off directly (numpy's linear interpolation).

Two modes:

  --state ST --year YEAR   one state-year on its own hectare grid (step 7 output).
      Output <ST_YEAR>/hectares/conf_stats_<ST>_<YEAR>.tif, bands
        n, mean, std, min, p10, p25, median, p75, p90, max
      (n = 0 where imaged without detections, NaN elsewhere). n must equal step 7's n_trees.

  --template [TIF]         any map on the 100 m hectare grid built from step 7 maps (default:
      _merged/hectares_merged_md1_clipped_watermasked.tif). The state-years are read from its
      SOURCES tag (written by step 9) or given with --sources ST_YEAR,... Points of all those
      state-years are POOLED per cell: where states overlap (border quarter-quads, whose
      n_trees is the mean of the states' counts), mean / median / std are over all the
      detections behind that cell. Only cells with data in the template (n_trees finite) get
      values, so masked cells stay no data.
      Output <template stem>_conf.tif = all template bands + conf_mean, conf_median, conf_std
      (NaN where the cell has no detections). Check: pooled points = n_maps * n_trees in every
      cell (n_maps = 1 without an n_maps band).
      Order in the workflow: run this on the merged, clipped map BEFORE masking (step 14
      masks every band); in the 2026 run it was applied to the already-masked map.

std is the population standard deviation (ddof 0).
Memory: one packed int64 per point (cell index in the high 32 bits, the float32 conf bits in
the low 32 bits - for non-negative floats the bit order is the numeric order), sorted in
place: about 25-30 bytes per point at the peak (all 11 merged states, 1.14 B points: ~32 GB).
Run through sbatch (jobs/confstats.sbatch, ./submit.sh confstats ST YEAR;
jobs/confstats_template.sbatch, ./submit.sh confstats_template [--template TIF]).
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
TEMPLATE_STATS = ["mean", "median", "std"]          # bands conf_<stat> added in template mode


def load_step7():
    spec = importlib.util.spec_from_file_location("hect", os.path.join(HERE, "07_aggregate_hectares.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pack(cells, conf):
    """cell index (< 2^31) and conf (float32 >= 0) -> one sortable int64 per point."""
    import numpy as np
    c = np.ascontiguousarray(conf, dtype=np.float32)
    if (c < 0).any():
        raise ValueError("negative conf values cannot be packed")
    return (cells.astype(np.int64) << 32) | c.view(np.uint32).astype(np.int64)


def grouped_stats_packed(packed, wanted):
    """Exact per-cell statistics from packed (cell, conf) keys. Sorts `packed` in place.
    Returns (cells, {stat: float64 array}); always includes "n"."""
    import numpy as np
    packed.sort()
    k = packed >> 32
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    cells = k[starts]
    del k
    v = (packed & 0xFFFFFFFF).astype(np.uint32).view(np.float32)
    n = np.diff(np.r_[starts, len(v)])
    out = {"n": n.astype(np.float64)}
    if {"mean", "std"} & set(wanted):
        s1 = np.add.reduceat(v, starts, dtype=np.float64)
        out["mean"] = s1 / n
        if "std" in wanted:
            s2 = np.add.reduceat(np.square(v, dtype=np.float64), starts)
            out["std"] = np.sqrt(np.maximum(s2 / n - out["mean"] ** 2, 0.0))
    if "min" in wanted:
        out["min"] = v[starts].astype(np.float64)
    if "max" in wanted:
        out["max"] = v[starts + n - 1].astype(np.float64)
    for name, q in QUANTILES.items():
        if name in wanted:
            pos = starts + q * (n - 1)               # linear interpolation, as np.quantile
            lo = np.floor(pos).astype(np.int64)
            hi = np.minimum(lo + 1, starts + n - 1)
            out[name] = v[lo] + (v[hi].astype(np.float64) - v[lo]) * (pos - lo)
    return cells, out


def read_points(h7, root, st, yr, md, inference_subdir, grid_x0, grid_top, W, H, keep=None, t0=None):
    """md1 points of one state-year -> packed (cell, conf) on a W x H grid whose left edge is
    grid_x0 and top edge grid_top (in 100 m cells). keep: optional bool raster (H, W) of cells
    to keep. Returns (packed int64 array, n_read, n_off_grid, n_dropped_by_keep)."""
    import geopandas as gpd
    import numpy as np
    d_pts = os.path.join(pc.paths(root, st, yr)["base"], inference_subdir, "points_clipped")
    files = sorted(f for f in os.listdir(d_pts) if f.endswith(".gpkg") and not f.endswith(".part.gpkg"))
    parts, n_read, n_off, n_drop = [], 0, 0, 0
    for k, fname in enumerate(files, 1):
        g = h7.select_min_distance(gpd.read_file(os.path.join(d_pts, fname)), md, fname)
        if len(g):
            g = g.to_crs(h7.GRID_CRS)
            ix = np.floor(g.geometry.x.to_numpy() / h7.CELL).astype(np.int64)   # same as step 7
            iy = np.floor(g.geometry.y.to_numpy() / h7.CELL).astype(np.int64)
            col, row = ix - grid_x0, (grid_top - 1) - iy
            ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
            n_off += int((~ok).sum())
            col, row = col[ok], row[ok]
            conf = g["conf"].to_numpy(dtype=np.float32)[ok]
            if keep is not None:
                kk = keep[row, col]
                n_drop += int((~kk).sum())
                col, row, conf = col[kk], row[kk], conf[kk]
            parts.append(pack(row * W + col, conf))
            n_read += len(g)
        if k % 1000 == 0:
            print(f"    {st} {yr}: {k}/{len(files)} files, {n_read:,} points"
                  + (f" ({time.time() - t0:.0f}s)" if t0 else ""), flush=True)
    return (np.concatenate(parts) if parts else np.empty(0, np.int64)), n_read, n_off, n_drop


def run_state_year(a, h7):
    import numpy as np
    import rasterio
    st = a.state.upper()
    p = pc.paths(a.root, st, a.year)
    sfx = "" if a.min_distance == h7.DEFAULT_MIN_DISTANCE else f"_md{a.min_distance}"
    hect_tif = os.path.join(p["base"], "hectares", f"hectares_{st}_{a.year}{sfx}.tif")
    out_tif = os.path.join(p["base"], "hectares", f"conf_stats_{st}_{a.year}{sfx}.tif")
    if not os.path.exists(hect_tif):
        sys.exit(f"No hectare GeoTIFF at {hect_tif}; run step 7 first.")
    if os.path.exists(out_tif) and not a.overwrite:
        sys.exit(f"{out_tif} exists; use --overwrite")
    with rasterio.open(hect_tif) as src:
        prof = src.profile.copy()
        tr, W, H = src.transform, src.width, src.height
        bands = list(src.descriptions)
        n_trees = src.read(bands.index("n_trees") + 1)
        covered = src.read(bands.index("covered_frac") + 1)
    t0 = time.time()
    print(f"{st} {a.year}: grid {W} x {H} cells from {hect_tif}", flush=True)
    packed, n_pts, n_off, _ = read_points(h7, a.root, st, a.year, a.min_distance, a.inference_subdir,
                                         int(round(tr.c / h7.CELL)), int(round(tr.f / h7.CELL)), W, H, t0=t0)
    print(f"{n_pts:,} points read in {time.time() - t0:.0f}s; {n_off} outside the hectare grid", flush=True)
    cells, stats = grouped_stats_packed(packed, STATS)
    del packed
    rows, cols = cells // W, cells % W
    arr = np.full((len(STATS), H, W), np.nan, dtype=np.float32)
    arr[0][~np.isnan(covered)] = 0
    for b, name in enumerate(STATS):
        arr[b, rows, cols] = stats[name].astype(np.float32)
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
    print(f"Cells with points: {len(cells):,}; mean conf across cells: median {np.median(m):.3f}, "
          f"p10-p90 {np.percentile(m, 10):.3f}-{np.percentile(m, 90):.3f}", flush=True)
    print(f"Wrote {out_tif} ({len(STATS)} bands) in {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if diff.any() or n_off else 0)


def run_template(a, h7):
    import numpy as np
    import rasterio
    from rasterio.windows import Window
    tmpl = a.template or os.path.join(a.root, "_merged", "hectares_merged_md1_clipped_watermasked.tif")
    out_tif = os.path.splitext(tmpl)[0] + "_conf.tif"
    if os.path.exists(out_tif) and not a.overwrite:
        sys.exit(f"{out_tif} exists; use --overwrite")
    t0 = time.time()
    with rasterio.open(tmpl) as src:
        if src.crs.to_epsg() != 5070 or abs(src.transform.a - h7.CELL) > 1e-6:
            sys.exit(f"{tmpl}: expected the 100 m EPSG:5070 hectare grid")
        tr, W, H = src.transform, src.width, src.height
        names = list(src.descriptions)
        tags = src.tags()
        sources = a.sources or tags.get("SOURCES", "")
        sy = [s.strip() for s in sources.replace(";", ",").split(",") if s.strip()]
        if not sy:
            sys.exit("No state-years: the template has no SOURCES tag; pass --sources ST_YEAR,...")
        n_tr = src.read(names.index("n_trees") + 1).astype(np.float64)
        n_maps = (src.read(names.index("n_maps") + 1).astype(np.float64) if "n_maps" in names
                  else np.where(np.isfinite(n_tr), 1.0, np.nan))
        prof = src.profile.copy()
    keep = np.isfinite(n_tr)
    gx0, gtop = int(round(tr.c / h7.CELL)), int(round(tr.f / h7.CELL))
    print(f"template {tmpl} ({W} x {H} cells, {int(keep.sum()):,} with data); state-years: {', '.join(sy)}", flush=True)

    parts, tot_read = [], 0
    for s in sy:
        st, yr = s.split("_")
        pk, nr, no, nd = read_points(h7, a.root, st, int(yr), a.min_distance, a.inference_subdir,
                                     gx0, gtop, W, H, keep=keep, t0=t0)
        parts.append(pk)
        tot_read += nr
        print(f"  {s}: {nr:,} points; kept {len(pk):,}; outside the template grid {no:,}; "
              f"in cells without data (masked / outside the boundary) {nd:,}  ({time.time() - t0:.0f}s)", flush=True)
    packed = np.concatenate(parts)
    del parts
    print(f"{len(packed):,} points kept of {tot_read:,}; sorting", flush=True)
    cells, stats = grouped_stats_packed(packed, TEMPLATE_STATS)
    del packed
    print(f"statistics for {len(cells):,} cells ({time.time() - t0:.0f}s)", flush=True)

    # check: pooled points per cell = n_maps * n_trees (merged n_trees is the mean of the counts)
    n_grid = np.zeros(H * W, np.float64)
    n_grid[cells] = stats["n"]
    n_grid = n_grid.reshape(H, W)
    bad = keep & (np.abs(n_grid - np.where(keep, n_maps * n_tr, 0.0)) > 1e-3)
    n_bad = int(bad.sum())
    print(f"Check: pooled points = n_maps * n_trees in {int(keep.sum()) - n_bad:,} of {int(keep.sum()):,} "
          f"cells with data; differing cells {n_bad:,}", flush=True)
    del n_grid, bad

    conf = {}
    for name in TEMPLATE_STATS:
        g = np.full(H * W, np.nan, np.float32)
        g[cells] = stats[name].astype(np.float32)
        conf[name] = g.reshape(H, W)
    del stats, cells

    out_names = names + [f"conf_{s}" for s in TEMPLATE_STATS]
    prof.update(count=len(out_names), dtype="float32", nodata=np.nan, bigtiff="IF_SAFER")
    acc = {b: dict(n=0, s=0.0, q=0.0, mn=np.inf, mx=-np.inf) for b in range(len(out_names))}
    tmp = out_tif[:-4] + ".part.tif"
    with rasterio.open(tmpl) as src, rasterio.open(tmp, "w", **prof) as dst:
        for r0 in range(0, H, 1000):
            h = min(1000, H - r0)
            win = Window(0, r0, W, h)
            x = src.read(window=win).astype(np.float32)
            o = np.concatenate([x] + [conf[s][r0:r0 + h][None] for s in TEMPLATE_STATS], axis=0)
            dst.write(o, window=win)
            for b in range(o.shape[0]):
                f = o[b][np.isfinite(o[b])]
                if f.size:
                    S = acc[b]
                    S["n"] += f.size; S["s"] += f.sum(dtype=np.float64); S["q"] += np.square(f, dtype=np.float64).sum()
                    S["mn"] = min(S["mn"], f.min()); S["mx"] = max(S["mx"], f.max())
        dst.descriptions = tuple(out_names)
        for b, S in acc.items():
            if S["n"]:
                m = S["s"] / S["n"]
                dst.update_tags(b + 1, STATISTICS_MINIMUM=f"{S['mn']:.6g}", STATISTICS_MAXIMUM=f"{S['mx']:.6g}",
                                STATISTICS_MEAN=f"{m:.6g}", STATISTICS_STDDEV=f"{np.sqrt(max(S['q'] / S['n'] - m * m, 0)):.6g}",
                                STATISTICS_VALID_PERCENT=f"{100.0 * S['n'] / (W * H):.4g}")
        dst.update_tags(**{k: v for k, v in tags.items() if not k.startswith("STATISTICS")})
        dst.update_tags(CONF_STATS=f"conf_mean/median/std of md{a.min_distance} points per cell, pooled over "
                                   f"{', '.join(sy)}; std ddof=0; NaN where no detections")
    os.replace(tmp, out_tif)
    m = conf["mean"][np.isfinite(conf["mean"])]
    md = conf["median"][np.isfinite(conf["median"])]
    print(f"cells with detections {m.size:,}; conf_mean p10/p50/p90 {np.round(np.percentile(m, [10, 50, 90]), 3)}; "
          f"conf_median p10/p50/p90 {np.round(np.percentile(md, [10, 50, 90]), 3)}", flush=True)
    print(f"Wrote {out_tif} ({os.path.getsize(out_tif) / 1e6:.0f} MB; bands {', '.join(out_names)}) "
          f"in {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if n_bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state")
    ap.add_argument("--year", type=int)
    ap.add_argument("--template", nargs="?", const="", default=None,
                    help="Template mode; TIF defaults to _merged/hectares_merged_md1_clipped_watermasked.tif")
    ap.add_argument("--sources", default="", help="Template mode: ST_YEAR list (default: template's SOURCES tag)")
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--inference_subdir", default="inference")
    ap.add_argument("--min_distance", type=int, default=1, help="Peak setting to summarise (as step 7)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    h7 = load_step7()
    if a.template is not None:
        run_template(a, h7)
    elif a.state and a.year:
        run_state_year(a, h7)
    else:
        sys.exit("Give --state ST --year YEAR, or --template [TIF]")


if __name__ == "__main__":
    main()
