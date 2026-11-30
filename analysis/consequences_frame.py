#!/usr/bin/env python3
"""
Consequences pilot (CONSEQUENCES_PLAN.md): per-state frame of all usable hectares, the base for every topic.

Hectares: inside the state (merged_state_id.tif), with data on the water- and 1985-forest-masked merged map
and fully imaged (covered_frac >= 0.99). Arrays (one entry per hectare), saved to
/scratch/rxv7nr/naip_pc/_analysis/consequences/frame_<ST>.npz:
  row, col             merged-grid indices (x, y = cell centre via the merged transform)
  n_trees, conf50      dead trees (md1) and those with confidence >= 0.5, NAIP year Y of the merged map
  acq_doy              NAIP flight day of year
  nirv_summer, savi_summer, treecover2000      greenness in Y (merged Landsat map), Hansen 2000 canopy cover
  fire_bits            uint64, bit (year - 1984) set when the hectare centre is inside an MTBS perimeter of that
                       year (fires 1984-2024)
  fire_bits_buf        the same with perimeters buffered by --buffer m (200)
  lcms_fire_all        share of the hectare with LCMS wildfire/prescribed fire, any year up to Y
  n_<year>             OR only: dead trees in 2012, 2014, 2016, 2020, 2022 from the Oregon time-series stack
                       (NaN where the hectare is not one of its common hectares)
Run through sbatch (consequences_frame.sbatch --state OR|CO).
"""
import argparse
import os

import numpy as np

ROOT = "/scratch/rxv7nr/naip_pc"
LC = os.path.join(ROOT, "_analysis", "loss_compare")
OUT = os.path.join(ROOT, "_analysis", "consequences")
MORT = os.path.join(ROOT, "_merged", "hectares_merged_md1_clipped_watermasked_forest1985.tif")
VI = os.path.join(ROOT, "_merged", "landsat_vi_merged_clipped.tif")
STACK = os.path.join(ROOT, "_analysis", "or_timeseries", "or_stack_2012_2014_2016_2020_2022.tif")
OR_YEARS = [2012, 2014, 2016, 2020, 2022]


def lookup(path, bands, xs, ys):
    """Values of bands of another 100 m raster at cell centres xs, ys (EPSG:5070); NaN outside."""
    import rasterio
    with rasterio.open(path) as s:
        d = list(s.descriptions)
        r, c = rasterio.transform.rowcol(s.transform, xs, ys)
        r, c = np.asarray(r), np.asarray(c)
        ok = (r >= 0) & (c >= 0) & (r < s.height) & (c < s.width)
        out = {}
        for b in bands:
            a = s.read(d.index(b) + 1)
            v = np.full(xs.size, np.nan, np.float32)
            v[ok] = a[r[ok], c[ok]]
            out[b] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--buffer", type=float, default=200)
    a = ap.parse_args()
    import geopandas as gpd
    import pandas as pd
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window
    st = a.state.upper()
    sid = pd.read_csv(os.path.join(LC, "merged_state_id.csv"))
    row = sid[sid.state == st].iloc[0]
    y = int(row.year)
    ids = rasterio.open(os.path.join(LC, "merged_state_id.tif")).read(1)
    rr, cc = np.nonzero(ids == row.id)
    win = Window(cc.min(), rr.min(), cc.max() - cc.min() + 1, rr.max() - rr.min() + 1)
    m = rasterio.open(MORT)
    T = m.window_transform(win)
    rd = lambda s, b: s.read(list(s.descriptions).index(b) + 1, window=win)
    n = rd(m, "n_trees")
    use = (np.isfinite(n) & (rd(m, "covered_frac") >= 0.99)
           & (ids[win.row_off:win.row_off + win.height, win.col_off:win.col_off + win.width] == row.id))
    R, C = np.nonzero(use)
    xs, ys = T * (C + 0.5, R + 0.5)
    xs, ys = np.asarray(xs), np.asarray(ys)
    out = dict(state=st, year=y, row=(R + win.row_off).astype(np.int32), col=(C + win.col_off).astype(np.int32),
               n_trees=n[use].astype(np.float32), conf50=rd(m, "n_trees_conf50")[use].astype(np.float32),
               acq_doy=rd(m, "acq_doy")[use].astype(np.float32))
    vi = rasterio.open(VI)
    for b in ("nirv_summer", "savi_summer"):
        out[b] = rd(vi, b)[use].astype(np.float32)
    print(f"{st} {y}: {use.sum():,} usable hectares", flush=True)

    # MTBS perimeters by year, plain and buffered
    g = gpd.read_file(os.path.join(ROOT, "_reference", "mtbs", f"mtbs_perims_{st}.geojson")).to_crs(m.crs)
    g = g[g.year.notna() & g.geometry.notna()]
    fb = np.zeros(use.sum(), np.uint64)
    fbb = np.zeros(use.sum(), np.uint64)
    for yr, gy in g.groupby("year"):
        bit = np.uint64(1) << np.uint64(int(yr) - 1984)
        for geoms, tgt in ((gy.geometry, fb), (gy.geometry.buffer(a.buffer), fbb)):
            r = rasterize(((geom, 1) for geom in geoms if geom is not None and not geom.is_empty),
                          out_shape=(int(win.height), int(win.width)), transform=T, fill=0, dtype="uint8")
            tgt[r[use] == 1] |= bit
    out["fire_bits"], out["fire_bits_buf"] = fb, fbb
    print(f"MTBS {len(g)} fires; hectares ever inside a perimeter {np.mean(fb > 0):.1%}, within {a.buffer:g} m "
          f"{np.mean(fbb > 0):.1%}", flush=True)

    # LCMS fire (any year up to Y) and Hansen canopy cover 2000
    lp = os.path.join(LC, f"loss_products_merged_{st}_{y}.tif")
    if not os.path.exists(lp):
        lp = os.path.join(LC, f"loss_products_{st}_{y}.tif")         # OR: the OR 2022 run (its own grid)
    v = lookup(lp, ["lcms_fire_all", "hansen_treecover2000"], xs, ys)
    out["lcms_fire_all"], out["treecover2000"] = v["lcms_fire_all"], v["hansen_treecover2000"]
    print(f"LCMS fire source {os.path.basename(lp)}; share with LCMS fire >= 5%: "
          f"{np.nanmean(out['lcms_fire_all'] >= 0.05):.1%}", flush=True)

    if st == "OR":
        v = lookup(STACK, [f"n_trees_{yy}" for yy in OR_YEARS], xs, ys)
        for yy in OR_YEARS:
            out[f"n_{yy}"] = v[f"n_trees_{yy}"]
        ok = np.all([np.isfinite(out[f"n_{yy}"]) for yy in OR_YEARS], axis=0)
        print(f"Oregon time series available for {ok.mean():.1%} of the frame; agreement of n_2022 with the merged "
              f"map: {np.mean(out['n_2022'][ok] == out['n_trees'][ok]):.1%} identical", flush=True)

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"frame_{st}.npz"), **out)
    fire_excl = ((fb_before := (fbb & ((np.uint64(1) << np.uint64(y - 1984 + 1)) - np.uint64(1)))) > 0) | \
                (np.nan_to_num(out["lcms_fire_all"]) >= 0.05)
    season = (out["acq_doy"] >= 121) & (out["acq_doy"] <= 243)
    print(f"fire-excluded (MTBS 1984-{y} + {a.buffer:g} m, or LCMS fire): {fire_excl.mean():.1%}; flown May-Aug: "
          f"{season.mean():.1%}; usable for topics 1-3 & 5: {np.mean(~fire_excl & season):.1%} "
          f"({int(np.sum(~fire_excl & season)):,} ha)", flush=True)
    print("wrote", os.path.join(OUT, f"frame_{st}.npz"))


if __name__ == "__main__":
    main()
