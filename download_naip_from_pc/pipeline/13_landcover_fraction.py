#!/usr/bin/env python3
"""
Step 13 (PC) - Share of each 100 m hectare cell in given NLCD 2008 classes (default: open water).

Computed like forest_frac in step 7: the 30 m NLCD 2008 land-cover classes (exported once per
state by `00_export_nlcd.py --product landcover`, _reference/nlcd2008_landcover/<ST>.tif) are
turned into an indicator (1 = class in --classes, 0 = other class, no data = NaN) and
area-averaged onto the 100 m EPSG:5070 grid of a template map, so the value is the share of
the cell's NLCD-covered area in those classes.

Template (the grid and extent of the output):
  --state ST --year YEAR   that state-year's hectare map (step 7); uses that state's NLCD
                           -> <ST_YEAR>/hectares/<name>_<ST>_<YEAR>.tif
  --template TIF           any map on the 100 m hectare grid (default: the clipped multi-state
                           map _merged/hectares_merged_md1_clipped.tif); uses every state's NLCD
                           that overlaps (identical data where they overlap; per cell the state
                           raster covering most of the cell is used)
                           -> <template dir>/<name>_<template name>.tif
Bands (float32, NaN = no value):
  <name>            share of the cell's NLCD area in --classes (0-1)   [default name water_frac]
  nlcd_valid_frac   share of the cell with NLCD data (below 1 at coasts/borders)
Only cells with data in the template are written (its first band finite), unless --all_cells.
Exact GDAL band statistics are stored. Works in strips of rows.

--nlcd_year YEAR uses the land cover exported with 00_export_nlcd.py --nlcd_year (default 2008;
e.g. 1985 = Annual NLCD Collection 1, the oldest year), _reference/nlcd<YEAR>_landcover/.

Default classes: pc.WATER_CLASSES = [11] (Open Water). Other options: 12 (perennial ice/snow),
95 (emergent herbaceous wetlands), 90 (woody wetlands - a forest class here).
Run through sbatch (jobs/landcover_fraction.sbatch / ./submit.sh landcover ...).
"""
import argparse
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_common as pc  # noqa: E402

CELL = 100.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--state")
    ap.add_argument("--year", type=int)
    ap.add_argument("--template", default="")
    ap.add_argument("--classes", default=",".join(map(str, pc.WATER_CLASSES)), help="NLCD class codes, comma list")
    ap.add_argument("--name", default="water_frac", help="Band and file name prefix")
    ap.add_argument("--all_cells", action="store_true", help="Also write cells where the template has no data")
    ap.add_argument("--strip_rows", type=int, default=500)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--nlcd_year", type=int, default=2008)
    a = ap.parse_args()

    import numpy as np
    import rasterio
    import rasterio.errors
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.windows import Window, from_bounds

    classes = [int(c) for c in a.classes.split(",") if c.strip()]
    if a.state:
        st = a.state.upper()
        if not a.year:
            sys.exit("--state needs --year")
        p = pc.paths(a.root, st, a.year)
        tmpl = os.path.join(p["base"], "hectares", f"hectares_{st}_{a.year}.tif")
        out = os.path.join(p["base"], "hectares", f"{a.name}_{st}_{a.year}.tif")
        lcs = [pc.landcover_path(a.root, st, a.nlcd_year)]
    else:
        tmpl = a.template or os.path.join(a.root, "_merged", "hectares_merged_md1_clipped.tif")
        out = os.path.join(os.path.dirname(tmpl), f"{a.name}_{os.path.splitext(os.path.basename(tmpl))[0]}.tif")
        lcs = sorted(glob.glob(os.path.join(pc.landcover_dir(a.root, a.nlcd_year), "*.tif")))
    missing = [x for x in lcs if not os.path.exists(x)]
    if missing or not lcs:
        sys.exit(f"NLCD land cover missing: {missing or 'none exported'} (./submit.sh nlcd --landcover [--year YEAR] ST ...)")
    if os.path.exists(out) and not a.overwrite:
        sys.exit(f"{out} exists; use --overwrite")

    t0 = time.time()
    with rasterio.open(tmpl) as t:
        if t.crs.to_epsg() != 5070 or abs(t.transform.a - CELL) > 1e-6:
            sys.exit(f"{tmpl}: expected the 100 m EPSG:5070 hectare grid")
        tr, W, H = t.transform, t.width, t.height
        prof = dict(driver="GTiff", width=W, height=H, count=2, dtype="float32", nodata=np.nan, crs=t.crs,
                    transform=tr, compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256,
                    bigtiff="IF_SAFER")
        print(f"template {tmpl} ({W} x {H} cells); classes {classes}; NLCD: "
              f"{', '.join(os.path.basename(x)[:-4] for x in lcs)}", flush=True)
        srcs = [rasterio.open(x) for x in lcs]
        stats = {b: dict(n=0, s=0.0, q=0.0, mn=np.inf, mx=-np.inf) for b in (0, 1)}
        n_cells = n_water = n_all = 0
        hist = np.zeros(11)
        tmp = out + ".part.tif"
        with rasterio.open(tmp, "w", **prof) as dst:
            for r0 in range(0, H, a.strip_rows):
                h = min(a.strip_rows, H - r0)
                swin = Window(0, r0, W, h)
                str_ = t.window_transform(swin)
                has = np.ones((h, W), bool) if a.all_cells else np.isfinite(t.read(1, window=swin))
                best_v = np.zeros((h, W), np.float32)
                frac = np.full((h, W), np.nan, np.float32)
                if has.any():
                    x0, y1 = str_ * (0, 0)
                    x1, y0 = str_ * (W, h)
                    for s in srcs:
                        l, b, rr, tt = transform_bounds("EPSG:5070", s.crs, x0, y0, x1, y1, densify_pts=21)
                        win = from_bounds(l - 300, b - 300, rr + 300, tt + 300, s.transform).round_offsets().round_lengths()
                        try:
                            win = win.intersection(Window(0, 0, s.width, s.height))
                        except rasterio.errors.WindowError:        # strip outside this state's raster
                            continue
                        if win.width < 1 or win.height < 1:
                            continue
                        m = s.read(1, window=win)
                        if not (m != 0).any():
                            continue
                        ind = np.where(m == 0, np.nan, np.isin(m, classes).astype(np.float32))
                        val = (m != 0).astype(np.float32)
                        f = np.full((h, W), np.nan, np.float32)
                        v = np.zeros((h, W), np.float32)
                        kw = dict(src_transform=s.window_transform(win), src_crs=s.crs, dst_transform=str_,
                                  dst_crs="EPSG:5070", resampling=Resampling.average)
                        reproject(ind, f, src_nodata=np.nan, dst_nodata=np.nan, **kw)
                        reproject(val, v, **kw)
                        better = v > best_v
                        frac = np.where(better, f, frac)
                        best_v = np.where(better, v, best_v)
                o = np.full((2, h, W), np.nan, np.float32)
                o[0] = np.where(has & (best_v > 0), frac, np.nan)
                o[1] = np.where(has, best_v, np.nan)
                dst.write(o, window=swin)
                for b in (0, 1):
                    vv = o[b][np.isfinite(o[b])]
                    if vv.size:
                        S = stats[b]
                        S["n"] += vv.size; S["s"] += vv.sum(dtype=np.float64); S["q"] += np.square(vv, dtype=np.float64).sum()
                        S["mn"] = min(S["mn"], vv.min()); S["mx"] = max(S["mx"], vv.max())
                w = o[0][np.isfinite(o[0])]
                n_cells += w.size
                n_water += int((w > 0).sum())
                n_all += int((w >= 0.999).sum())
                hist += np.histogram(w, [0, 1e-9, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])[0]
                if (r0 // a.strip_rows) % 10 == 0:
                    print(f"  rows {r0 + h}/{H} ({time.time() - t0:.0f}s)", flush=True)
            dst.descriptions = (a.name, "nlcd_valid_frac")
            for b in (0, 1):
                S = stats[b]
                if S["n"]:
                    m = S["s"] / S["n"]
                    dst.update_tags(b + 1, STATISTICS_MINIMUM=f"{S['mn']:.6g}", STATISTICS_MAXIMUM=f"{S['mx']:.6g}",
                                    STATISTICS_MEAN=f"{m:.6g}", STATISTICS_STDDEV=f"{np.sqrt(max(S['q'] / S['n'] - m * m, 0)):.6g}",
                                    STATISTICS_VALID_PERCENT=f"{100.0 * S['n'] / (W * H):.4g}")
            dst.update_tags(SOURCE="NLCD 2008 (" + pc.NLCD_IMAGE + "), 30 m area-averaged to 100 m",
                            NLCD_CLASSES=",".join(map(str, classes)), TEMPLATE=os.path.basename(tmpl))
        os.replace(tmp, out)
        for s in srcs:
            s.close()
    print(f"\nWrote {out} in {time.time() - t0:.0f}s", flush=True)
    print(f"cells with a value {n_cells:,}; with any {a.name.replace('_frac', '')} (> 0) {n_water:,} ({n_water / max(n_cells, 1):.2%})", flush=True)
    labels = ["0", "(0,0.1)", "[0.1,0.2)", "[0.2,0.3)", "[0.3,0.4)", "[0.4,0.5)", "[0.5,0.6)", "[0.6,0.7)",
              "[0.7,0.8)", "[0.8,0.9)", "[0.9,1]"]
    print(f"{a.name} distribution: " + ", ".join(f"{l} {int(c):,}" for l, c in zip(labels, hist)), flush=True)
    print(f"cells >= 0.5: {int(hist[6:].sum()):,}; >= 0.999 (entirely in the classes): {n_all:,}", flush=True)


if __name__ == "__main__":
    main()
