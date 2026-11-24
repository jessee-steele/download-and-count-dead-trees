#!/usr/bin/env python3
"""
Step 11 (PC) - Aggregate a 100 m hectare map (step 7, 9 or 10 output) to coarse cells (default 1 and 5 km).

Input: a GeoTIFF on the 100 m EPSG:5070 hectare grid with bands named as in step 7
(n_trees, n_trees_conf50, covered_frac, forest_frac, acq_doy; optional n_maps, year_mean
from step 9). NaN = no data (cell not imaged, or outside the clip boundary).

Coarse grid: EPSG:5070, cells of --cell_km, snapped to multiples of the cell size (so every
run, state or dataset lands on the same coarse cells). A coarse cell holds (cell/100 m)^2
fine cells; any number of them may be missing.

Data gaps. Fine cells are missing because (a) they are outside the boundary (coast, border),
or (b) inside it but not imaged: quarter-quads skipped by the manifest (little forest) or not
processed. Counts are never filled in for missing cells; instead each coarse cell reports
how much of it was observed, plus densities over the observed area, so users can choose:
  n_trees, n_trees_conf50   SUM over observed fine cells (lower bound for the coarse cell)
  covered_ha                imaged area (sum of covered_frac; a fine cell is 1 ha)
  covered_frac              covered_ha / coarse cell area
  in_boundary_frac          share of the coarse cell inside --boundary (NaN band if no boundary)
  covered_frac_of_boundary  covered_ha / area inside the boundary (gaps INSIDE the study area)
  trees_per_ha              n_trees / covered_ha            (density over the imaged area)
  trees_conf50_per_ha       n_trees_conf50 / covered_ha
  forest_ha                 sum of forest_frac * covered_frac (forest within the imaged area)
  forest_frac               forest_ha / covered_ha
  trees_per_forest_ha       n_trees / forest_ha (NaN when forest_ha < --min_forest_ha)
  acq_doy                   mean day of year, weighted by covered area
  year_mean                 mean imagery year, weighted by covered area (if the input has it)
  multi_map_frac            share of covered_ha averaged from > 1 state map (if input has n_maps)
  conf_mean                 (only if the input has conf_mean, step 8 template mode) mean detection
                            confidence over ALL points in the coarse cell: fine-cell conf_mean
                            weighted by its point count n_trees * n_maps (n_trees if no n_maps),
                            i.e. exactly the mean of the pooled points. Other conf bands
                            (conf_median, conf_std) cannot be rebuilt from fine cells and are
                            not carried over. NaN where the cell has no detections.
Densities are NaN where covered_frac < --min_covered_frac (default 0.05: too little imaged
area for a stable density); sums and coverage are always written where anything was observed.
A coarse cell with no observed fine cell is NaN in every band.

Mean mode (--mode mean; chosen automatically when the input has no n_trees band, e.g. the
step-12 Landsat NIRv/SAVI maps): every input band becomes a WEIGHTED MEAN over the fine cells
that have a value, never a sum:
  bands ending in _matched, and mean_dt_days / widened_frac   weight = valid_frac_matched
  bands ending in _summer                                     weight = valid_frac_summer
  (valid_frac_*, n_clear_* and all other bands)                weight = 1 per fine cell with data
so an index is the area-weighted mean over the 30 m pixels that actually had a clear value.
Added bands: data_frac (share of the coarse cell's fine cells with any value),
in_boundary_frac (as above), valid_ha_matched / valid_ha_summer (hectares of valid index
values). Index bands are NaN where valid_ha / coarse cell area < --min_covered_frac.

Outputs (beside the input unless --out_dir): <input stem>_<N>km.tif, float32, NaN = no data,
exact GDAL band statistics. Works in strips of coarse rows (bounded memory).
Run through sbatch (jobs/aggregate_coarse.sbatch).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_common as pc  # noqa: E402

FINE = 100.0
OUT_BANDS = ["n_trees", "n_trees_conf50", "covered_ha", "covered_frac", "in_boundary_frac",
             "covered_frac_of_boundary", "trees_per_ha", "trees_conf50_per_ha", "forest_ha", "forest_frac",
             "trees_per_forest_ha", "acq_doy", "year_mean", "multi_map_frac"]


def aggregate(inp, out, cell_km, boundary, min_covered_frac, min_forest_ha, strip_rows):
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    t0 = time.time()
    k = int(round(cell_km * 1000 / FINE))            # fine cells per coarse cell side
    C = k * FINE
    strip_cells = max(1, strip_rows // k)        # coarse rows per read strip
    with rasterio.open(inp) as src:
        if src.crs.to_epsg() != 5070 or abs(src.transform.a - FINE) > 1e-6 or abs(src.transform.e + FINE) > 1e-6:
            sys.exit(f"{inp}: expected the 100 m EPSG:5070 hectare grid")
        d = list(src.descriptions)
        need = ["n_trees", "n_trees_conf50", "covered_frac"]
        if any(b not in d for b in need):
            sys.exit(f"{inp}: needs bands {need}, has {d}")
        bi = {b: d.index(b) + 1 for b in d if b}
        out_bands = OUT_BANDS + (["conf_mean"] if "conf_mean" in bi else [])
        x0, y1 = src.transform.c, src.transform.f            # top-left of the input
        x1, y0 = x0 + src.width * FINE, y1 - src.height * FINE
        X0, Y1 = np.floor(x0 / C) * C, np.ceil(y1 / C) * C   # snapped coarse grid
        X1, Y0 = np.ceil(x1 / C) * C, np.floor(y0 / C) * C
        NX, NY = int(round((X1 - X0) / C)), int(round((Y1 - Y0) / C))
        col_off = int(round((X0 - x0) / FINE))               # <= 0: fine column of the coarse grid's left edge
        row_off = int(round((y1 - Y1) / FINE))               # <= 0
        geom = None
        if boundary:
            import geopandas as gpd
            g = gpd.read_file(boundary)
            if g.crs is None or g.crs.to_epsg() != 5070:
                g = g.to_crs(5070)
            geom = g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union
        print(f"{os.path.basename(inp)} -> {cell_km:g} km cells ({k}x{k} fine cells): grid {NX} x {NY}"
              f"{'; boundary ' + os.path.basename(boundary) if boundary else ''}", flush=True)

        prof = dict(driver="GTiff", width=NX, height=NY, count=len(out_bands), dtype="float32", nodata=np.nan,
                    crs="EPSG:5070", transform=from_origin(X0, Y1, C, C), compress="deflate", predictor=3,
                    tiled=True, blockxsize=256, blockysize=256)
        arr = np.full((len(out_bands), NY, NX), np.nan, np.float32)    # small (coarse) -> in memory
        for cr in range(0, NY, strip_cells):
            ch = min(strip_cells, NY - cr)
            win = Window(col_off, row_off + cr * k, NX * k, ch * k)
            rd = lambda b: src.read(bi[b], window=win, boundless=True, fill_value=np.nan).astype(np.float64) \
                if b in bi else None
            n, n50, cov = rd("n_trees"), rd("n_trees_conf50"), rd("covered_frac")
            ff, doy, yr, nm = rd("forest_frac"), rd("acq_doy"), rd("year_mean"), rd("n_maps")
            obs = np.isfinite(n) & np.isfinite(cov)                    # observed fine cells
            cov = np.where(obs, cov, 0.0)

            def bsum(v, w=None):
                v = np.where(obs & np.isfinite(v), v if w is None else v * w, 0.0)
                return v.reshape(ch, k, NX, k).sum(axis=(1, 3))

            def bwmean(v):                                              # covered-weighted mean
                ok = obs & np.isfinite(v)
                num = np.where(ok, v * cov, 0).reshape(ch, k, NX, k).sum(axis=(1, 3))
                den = np.where(ok, cov, 0).reshape(ch, k, NX, k).sum(axis=(1, 3))
                with np.errstate(invalid="ignore", divide="ignore"):
                    return np.where(den > 0, num / den, np.nan)

            nobs = obs.reshape(ch, k, NX, k).sum(axis=(1, 3))
            N, N50, CH = bsum(n), bsum(n50), bsum(cov)
            area = float(k * k)                                         # ha per coarse cell
            if geom is not None:
                outside = geometry_mask([geom], out_shape=(ch * k, NX * k),
                                        transform=from_origin(X0, Y1 - cr * C, FINE, FINE), all_touched=False)
                inb = (~outside).reshape(ch, k, NX, k).mean(axis=(1, 3))
            else:
                inb = np.full((ch, NX), np.nan)
            FH = bsum(ff, cov) if ff is not None else np.full((ch, NX), np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                dens_ok = CH >= min_covered_frac * area
                o = {
                    "n_trees": N, "n_trees_conf50": N50, "covered_ha": CH, "covered_frac": CH / area,
                    "in_boundary_frac": inb,
                    "covered_frac_of_boundary": np.where(inb > 0, np.minimum(CH / (inb * area), 1.0), np.nan),
                    "trees_per_ha": np.where(dens_ok, N / CH, np.nan),
                    "trees_conf50_per_ha": np.where(dens_ok, N50 / CH, np.nan),
                    "forest_ha": FH, "forest_frac": np.where(CH > 0, FH / CH, np.nan),
                    "trees_per_forest_ha": np.where(dens_ok & (FH >= min_forest_ha), N / FH, np.nan),
                    "acq_doy": bwmean(doy) if doy is not None else np.full((ch, NX), np.nan),
                    "year_mean": bwmean(yr) if yr is not None else np.full((ch, NX), np.nan),
                    "multi_map_frac": (np.where(CH > 0, bsum((nm > 1).astype(float), cov) / CH, np.nan)
                                       if nm is not None else np.full((ch, NX), np.nan)),
                }
                if "conf_mean" in bi:                                   # point-weighted mean confidence
                    cm = rd("conf_mean")
                    npts = n * (np.where(np.isfinite(nm), nm, 1.0) if nm is not None else 1.0)
                    okc = obs & np.isfinite(cm) & (npts > 0)
                    num = np.where(okc, cm * npts, 0.0).reshape(ch, k, NX, k).sum(axis=(1, 3))
                    den = np.where(okc, npts, 0.0).reshape(ch, k, NX, k).sum(axis=(1, 3))
                    o["conf_mean"] = np.where(den > 0, num / den, np.nan)
            has = nobs > 0
            for b, name in enumerate(out_bands):
                arr[b, cr:cr + ch] = np.where(has, o[name], np.nan)
            # in_boundary_frac is informative even where nothing was observed
            arr[OUT_BANDS.index("in_boundary_frac"), cr:cr + ch] = np.where(inb > 0, inb, np.nan) \
                if geom is not None else np.nan
        tmp = out + ".part.tif"
        with rasterio.open(tmp, "w", **prof) as dst:
            dst.write(arr)
            dst.descriptions = tuple(out_bands)
            for b in range(arr.shape[0]):
                v = arr[b][np.isfinite(arr[b])]
                if v.size:
                    dst.update_tags(b + 1, STATISTICS_MINIMUM=f"{v.min():.6g}", STATISTICS_MAXIMUM=f"{v.max():.6g}",
                                    STATISTICS_MEAN=f"{v.mean(dtype=np.float64):.6g}",
                                    STATISTICS_STDDEV=f"{v.std(dtype=np.float64):.6g}",
                                    STATISTICS_VALID_PERCENT=f"{100.0 * v.size / arr[b].size:.4g}")
            tags = {kk: vv for kk, vv in src.tags().items() if not kk.startswith("STATISTICS")}
            dst.update_tags(**tags)
            if "conf_mean" in bi:
                dst.update_tags(CONF_MEAN="mean of pooled points: fine conf_mean weighted by n_trees * n_maps")
            dst.update_tags(SOURCE=os.path.basename(inp), CELL_KM=f"{cell_km:g}",
                            MIN_COVERED_FRAC=str(min_covered_frac), MIN_FOREST_HA=str(min_forest_ha),
                            BOUNDARY=os.path.basename(boundary) if boundary else "none")
        os.replace(tmp, out)
    # summary
    g = {b: arr[out_bands.index(b)] for b in out_bands}
    has = np.isfinite(g["n_trees"])
    cf = g["covered_frac_of_boundary"] if boundary else g["covered_frac"]
    print(f"  coarse cells with data {has.sum():,} of {NX * NY:,}; n_trees total {np.nansum(g['n_trees']):,.0f} "
          f"(conf>=0.5 {np.nansum(g['n_trees_conf50']):,.0f}); imaged {np.nansum(g['covered_ha']):,.0f} ha", flush=True)
    q = np.nanpercentile(cf[has], [10, 50, 90])
    print(f"  coverage of each cell's {'in-boundary ' if boundary else ''}area: p10/p50/p90 {np.round(q, 3)}; "
          f"cells < 50% covered {np.mean(cf[has] < 0.5):.3f}; density NaN (covered < {min_covered_frac:g}) "
          f"{np.mean(has & ~np.isfinite(g['trees_per_ha'])) / max(np.mean(has), 1e-9):.3f}", flush=True)
    if "conf_mean" in g:
        c = g["conf_mean"][np.isfinite(g["conf_mean"])]
        print(f"  conf_mean: cells {c.size:,}; p10/p50/p90 {np.round(np.percentile(c, [10, 50, 90]), 3)}", flush=True)
    print(f"  wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB) in {time.time() - t0:.0f}s", flush=True)


def mean_weight_band(name, bands):
    """Name of the band used as weight for `name` in mean mode (None = weight 1)."""
    if name.startswith("valid_frac") or name.startswith("n_clear"):
        return None            # per-pixel counts / shares over the whole imaged area
    if (name.endswith("_matched") or name in ("mean_dt_days", "widened_frac")) and "valid_frac_matched" in bands:
        return "valid_frac_matched"
    if name.endswith("_summer") and "valid_frac_summer" in bands:
        return "valid_frac_summer"
    return None


def aggregate_mean(inp, out, cell_km, boundary, min_covered_frac, strip_rows):
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    t0 = time.time()
    k = int(round(cell_km * 1000 / FINE))
    C = k * FINE
    strip_cells = max(1, strip_rows // k)
    with rasterio.open(inp) as src:
        if src.crs.to_epsg() != 5070 or abs(src.transform.a - FINE) > 1e-6 or abs(src.transform.e + FINE) > 1e-6:
            sys.exit(f"{inp}: expected the 100 m EPSG:5070 hectare grid")
        bands = [b for b in src.descriptions if b]
        if len(bands) != src.count:
            sys.exit(f"{inp}: every band needs a name (descriptions)")
        bi = {b: i + 1 for i, b in enumerate(src.descriptions)}
        x0, y1 = src.transform.c, src.transform.f
        x1, y0 = x0 + src.width * FINE, y1 - src.height * FINE
        X0, Y1 = np.floor(x0 / C) * C, np.ceil(y1 / C) * C
        X1, Y0 = np.ceil(x1 / C) * C, np.floor(y0 / C) * C
        NX, NY = int(round((X1 - X0) / C)), int(round((Y1 - Y0) / C))
        col_off, row_off = int(round((X0 - x0) / FINE)), int(round((y1 - Y1) / FINE))
        geom = None
        if boundary:
            import geopandas as gpd
            g = gpd.read_file(boundary)
            if g.crs is None or g.crs.to_epsg() != 5070:
                g = g.to_crs(5070)
            geom = g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union
        vf = [b for b in ("valid_frac_matched", "valid_frac_summer") if b in bands]
        out_bands = bands + ["data_frac", "in_boundary_frac"] + [b.replace("valid_frac", "valid_ha") for b in vf]
        print(f"{os.path.basename(inp)} -> {cell_km:g} km cells (mean mode, {k}x{k} fine cells): grid {NX} x {NY}", flush=True)
        for b in bands:
            print(f"   {b:24s} weight: {mean_weight_band(b, bands) or 'each fine cell with data'}", flush=True)
        arr = np.full((len(out_bands), NY, NX), np.nan, np.float32)
        area = float(k * k)
        for cr in range(0, NY, strip_cells):
            ch = min(strip_cells, NY - cr)
            win = Window(col_off, row_off + cr * k, NX * k, ch * k)
            rd = lambda b: src.read(bi[b], window=win, boundless=True, fill_value=np.nan).astype(np.float64)
            bsum = lambda a: a.reshape(ch, k, NX, k).sum(axis=(1, 3))
            data = np.zeros((ch * k, NX * k), bool)
            W = {}
            for b in vf:
                w = rd(b)
                W[b] = np.where(np.isfinite(w), w, 0.0)
                data |= np.isfinite(w)
            for i, b in enumerate(bands):
                v = rd(b)
                data |= np.isfinite(v)
                wb = mean_weight_band(b, bands)
                w = W[wb] if wb else np.ones_like(v)
                ok = np.isfinite(v) & (w > 0)
                num, den = bsum(np.where(ok, v * w, 0.0)), bsum(np.where(ok, w, 0.0))
                with np.errstate(invalid="ignore", divide="ignore"):
                    m = np.where(den > 0, num / den, np.nan)
                if wb:                                   # index bands: need enough valid area
                    m = np.where(bsum(W[wb]) >= min_covered_frac * area, m, np.nan)
                arr[i, cr:cr + ch] = m
            nd = bsum(data.astype(float))
            has = nd > 0
            j = len(bands)
            arr[j, cr:cr + ch] = np.where(has, nd / area, np.nan)
            if geom is not None:
                outside = geometry_mask([geom], out_shape=(ch * k, NX * k),
                                        transform=from_origin(X0, Y1 - cr * C, FINE, FINE), all_touched=False)
                inb = (~outside).reshape(ch, k, NX, k).mean(axis=(1, 3))
                arr[j + 1, cr:cr + ch] = np.where(inb > 0, inb, np.nan)
            for t, b in enumerate(vf):
                arr[j + 2 + t, cr:cr + ch] = np.where(has, bsum(W[b]), np.nan)
            for i in range(len(bands)):
                arr[i, cr:cr + ch] = np.where(has, arr[i, cr:cr + ch], np.nan)
        tmp = out + ".part.tif"
        prof = dict(driver="GTiff", width=NX, height=NY, count=len(out_bands), dtype="float32", nodata=np.nan,
                    crs="EPSG:5070", transform=from_origin(X0, Y1, C, C), compress="deflate", predictor=3,
                    tiled=True, blockxsize=256, blockysize=256)
        with rasterio.open(tmp, "w", **prof) as dst:
            dst.write(arr)
            dst.descriptions = tuple(out_bands)
            for b in range(arr.shape[0]):
                v = arr[b][np.isfinite(arr[b])]
                if v.size:
                    dst.update_tags(b + 1, STATISTICS_MINIMUM=f"{v.min():.6g}", STATISTICS_MAXIMUM=f"{v.max():.6g}",
                                    STATISTICS_MEAN=f"{v.mean(dtype=np.float64):.6g}",
                                    STATISTICS_STDDEV=f"{v.std(dtype=np.float64):.6g}",
                                    STATISTICS_VALID_PERCENT=f"{100.0 * v.size / arr[b].size:.4g}")
            tags = {kk: vv for kk, vv in src.tags().items() if not kk.startswith("STATISTICS")}
            dst.update_tags(**tags)
            dst.update_tags(SOURCE=os.path.basename(inp), CELL_KM=f"{cell_km:g}", MODE="weighted mean",
                            MIN_COVERED_FRAC=str(min_covered_frac),
                            BOUNDARY=os.path.basename(boundary) if boundary else "none")
        os.replace(tmp, out)
    has = np.isfinite(arr[len(bands)])
    print(f"  coarse cells with data {has.sum():,} of {NX * NY:,}; data_frac p10/p50/p90 "
          f"{np.round(np.nanpercentile(arr[len(bands)][has], [10, 50, 90]), 3)}", flush=True)
    for b in bands[:4]:
        v = arr[bands.index(b)]
        print(f"  {b:16s} p10/p50/p90 {np.round(np.nanpercentile(v[np.isfinite(v)], [10, 50, 90]), 4)}; "
              f"NaN among cells with data {np.mean(~np.isfinite(v[has])):.3f}", flush=True)
    print(f"  wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB) in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--input", default="", help="Default <root>/_merged/hectares_merged_md1_clipped.tif")
    ap.add_argument("--cell_km", default="1,5", help="Comma list of coarse cell sizes in km (multiples of 0.1)")
    ap.add_argument("--boundary", default="",
                    help="Polygon for in_boundary_frac (default: the dissolved target-state boundary if it exists)")
    ap.add_argument("--no_boundary", action="store_true")
    ap.add_argument("--min_covered_frac", type=float, default=0.05,
                    help="Densities NaN below this imaged share of the coarse cell")
    ap.add_argument("--min_forest_ha", type=float, default=10.0, help="trees_per_forest_ha NaN below this forest area")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--strip_rows", type=int, default=800, help="Fine (100 m) rows per read strip (memory)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--mode", choices=["auto", "trees", "mean"], default="auto",
                    help="trees: dead-tree counts (sums, densities); mean: weighted means of every band "
                         "(index maps such as step 12); auto: trees if the input has an n_trees band")
    a = ap.parse_args()

    inp = a.input or os.path.join(a.root, "_merged", "hectares_merged_md1_clipped.tif")
    bnd = None
    if not a.no_boundary:
        bnd = a.boundary or os.path.join(a.root, "_reference", "state_boundaries", "target_states_cb2025_dissolved_5070.shp")
        if not os.path.exists(bnd):
            if a.boundary:
                sys.exit(f"Boundary not found: {bnd}")
            print(f"(no boundary at {bnd}; in_boundary_frac left NaN)", flush=True)
            bnd = None
    out_dir = a.out_dir or os.path.dirname(inp)
    os.makedirs(out_dir, exist_ok=True)
    mode = a.mode
    if mode == "auto":
        import rasterio
        with rasterio.open(inp) as src:
            mode = "trees" if "n_trees" in src.descriptions else "mean"
    print(f"mode: {mode}", flush=True)
    for s in a.cell_km.split(","):
        km = float(s)
        if abs(km * 10 - round(km * 10)) > 1e-9 or km <= 0:
            sys.exit(f"--cell_km {s}: must be a positive multiple of 0.1 km")
        out = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(inp))[0]}_{km:g}km.tif")
        if os.path.exists(out) and not a.overwrite:
            sys.exit(f"{out} exists; use --overwrite")
        if mode == "trees":
            aggregate(inp, out, km, bnd, a.min_covered_frac, a.min_forest_ha, a.strip_rows)
        else:
            aggregate_mean(inp, out, km, bnd, a.min_covered_frac, a.strip_rows)


if __name__ == "__main__":
    main()
