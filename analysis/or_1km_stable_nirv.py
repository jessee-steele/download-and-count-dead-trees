#!/usr/bin/env python3
"""
One-off analysis: the stable-NIRv / NIRv-level analysis of or_stable_nirv_by_level.py repeated on
1 km cells instead of 1 ha cells.

1 km Oregon time series (built here from the same 100 m stack, so the hectares and water mask
are identical): or_stack_2012_2014_2016_2020_2022.tif is padded to the EPSG:5070 1 km grid
(snapped to multiples of 1000 m, as pipeline step 11) and cut into 10 x 10 hectare blocks.
Only hectares valid in all five years (n_trees finite every year) are used; a 1 km cell is kept
when >= --min_valid (75) of its 100 hectares are valid. Per cell and year:
  n_km2  = mean n_trees of the valid hectares x 100  (dead trees per km2; normalises partial cells)
  nirv   = mean nirv_matched of the valid hectares (cell dropped for that year if < half have NIRv)
Then, as at 1 ha: stable NIRv = |nirv_y1 - nirv_y0| <= --nirv_margin (0.02); dead-tree groups by
n_km2 change y0 -> y1 with --tree_margin (default 50 per km2 = 0.5 per hectare on average;
sensitivity to other margins is printed); NIRv level = terciles of each cell's mean NIRv.
Also prints the 3x3 matrix (dead-tree change x NIRv change) at 1 km.

Outputs in /scratch/rxv7nr/naip_pc/_analysis/or_timeseries_1km:
  or_stack_1km.tif                  n_km2_<y>, nirv_<y> per year, n_valid_ha
  or_1km_stable_nirv_by_level.csv   same columns as or_stable_nirv_by_level.csv (hectares = 1 km cells)
  or_1km_stable_nirv_by_level.png, _sd.png, _pct.png
Options (outputs get a suffix, e.g. or_1km_stable_nirv_by_level_forest1985_summer.csv, so earlier runs are kept):
  --forest_min 0.5   drop hectares whose NLCD 1985 forest share (FOREST85) is < 0.5 or missing, before the 1 km
                     aggregation (same rule as the merged *_forest1985 maps) -> suffix _forest1985
  --nirv_band summer peak-summer NIRv (Landsat 1 Jul - 31 Aug of each NAIP year, step 12) instead of the NIRv
                     matched to the NAIP flight date (+-16 / 32 days) -> suffix _summer
Also prints the NIRv noise at 1 km (|change y0 -> y1| on cells with < 10 dead trees/km2 both years), the
basis for --nirv_margin.
--replot redraws from the CSV. R: or_stable_nirv_by_level.R works on this CSV too. Run through sbatch.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import or_stable_nirv_by_level as L  # noqa: E402

STACK = "/scratch/rxv7nr/naip_pc/_analysis/or_timeseries/or_stack_2012_2014_2016_2020_2022.tif"
OUT = "/scratch/rxv7nr/naip_pc/_analysis/or_timeseries_1km"
YEARS = L.YEARS
K = 10   # hectares per 1 km side
FOREST85 = "/scratch/rxv7nr/naip_pc/_merged/forest_frac_nlcd1985_grid_target_states_100m.tif"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--y0", type=int, default=2012)
    ap.add_argument("--y1", type=int, default=2022)
    ap.add_argument("--nirv_margin", type=float, default=0.02)
    ap.add_argument("--tree_margin", type=float, default=50, help="Dead trees per km2")
    ap.add_argument("--min_valid", type=int, default=75)
    ap.add_argument("--forest_min", type=float, default=0, help="NLCD 1985 forest share; 0 = no mask")
    ap.add_argument("--nirv_band", choices=["matched", "summer"], default="matched")
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import pandas as pd
    a.tag = ("_forest1985" if a.forest_min > 0 else "") + ("_summer" if a.nirv_band == "summer" else "")
    csv = os.path.join(OUT, f"or_1km_stable_nirv_by_level{a.tag}.csv")
    if not a.replot:
        n, v, nvalid, transform = build_1km(a)
        nkm = {y: n[i] for i, y in enumerate(YEARS)}
        nirv = {y: v[i] for i, y in enumerate(YEARS)}
        keep = nvalid >= a.min_valid
        print(f"1 km cells with >= {a.min_valid} valid hectares: {int(keep.sum()):,} "
              f"(of {int((nvalid > 0).sum()):,} with any)", flush=True)
        dv = nirv[a.y1] - nirv[a.y0]
        dn = nkm[a.y1] - nkm[a.y0]
        ok = keep & np.isfinite(dv)
        quiet = ok & (nkm[a.y0] < 10) & (nkm[a.y1] < 10)
        print(f"NIRv ({a.nirv_band}) noise, |change {a.y0}->{a.y1}| on {int(quiet.sum()):,} cells with < 10 dead "
              f"trees/km2 both years: p50 {np.percentile(np.abs(dv[quiet]), 50):.4f}, "
              f"p68 {np.percentile(np.abs(dv[quiet]), 68):.4f}, p90 {np.percentile(np.abs(dv[quiet]), 90):.4f}",
              flush=True)
        matrix(dn[ok], dv[ok], a)
        stable = ok & (np.abs(dv) <= a.nirv_margin)
        print(f"\nstable NIRv cells: {int(stable.sum()):,} ({stable.sum() / ok.sum():.1%})", flush=True)
        print("sensitivity of the dead-tree groups on stable-NIRv cells to the margin (per km2):", flush=True)
        for tm in (25, 50, 100, 250, 500):
            x = dn[stable]
            print(f"  +-{tm:>3}: increased {np.mean(x > tm):6.1%}  stable {np.mean(np.abs(x) <= tm):6.1%}  "
                  f"decreased {np.mean(x < -tm):6.1%}", flush=True)
        nn = {y: nkm[y][stable].astype(np.float64) for y in YEARS}
        lvl_v = np.nanmean(np.stack([nirv[y][stable] for y in YEARS]), axis=0)
        q1, q2 = np.nanpercentile(lvl_v, [100 / 3, 200 / 3])
        lo, hi = float(np.nanmin(lvl_v)), float(np.nanmax(lvl_v))
        levels = {"High NIRv": (lvl_v > q2, q2, hi), "Medium NIRv": ((lvl_v > q1) & (lvl_v <= q2), q1, q2),
                  "Low NIRv": (lvl_v <= q1, lo, q1)}
        d = nn[a.y1] - nn[a.y0]
        tm = a.tree_margin
        groups = {"All stable-NIRv hectares": np.ones(d.size, bool),
                  f"Dead trees increased (> +{tm:g})": d > tm,
                  f"Dead trees stable (±{tm:g})": np.abs(d) <= tm,
                  f"Dead trees decreased (< −{tm:g})": d < -tm}
        rows = []
        for lv, (lm, l0, l1) in levels.items():
            for g, gm in groups.items():
                m = lm & gm
                for y in YEARS:
                    x = nn[y][m]
                    if x.size == 0:
                        x = np.array([np.nan])
                    rows.append(dict(nirv_level=lv, nirv_lo=l0, nirv_hi=l1, group=g, year=y, hectares=int(m.sum()),
                                     mean=np.nanmean(x), std=np.nanstd(x, ddof=1) if x.size > 1 else np.nan,
                                     median=np.nanmedian(x), p10=np.nanpercentile(x, 10), p25=np.nanpercentile(x, 25),
                                     p75=np.nanpercentile(x, 75), p90=np.nanpercentile(x, 90),
                                     share_ge1=np.mean(x >= 1), share_ge50=np.mean(x >= 50), total=np.nansum(x),
                                     nirv_mean=float(np.nanmean(lvl_v[m])) if m.any() else np.nan,
                                     nirv_band=a.nirv_band, forest_min=a.forest_min))
        df = pd.DataFrame(rows)
        df.to_csv(csv, index=False, float_format="%.6g")
        pd.set_option("display.width", 220)
        print(f"\nNIRv tercile cut-points (1 km): {q1:.4f}, {q2:.4f}", flush=True)
        print(df[["nirv_level", "group", "year", "hectares", "mean", "median", "p25", "p75", "p90"]]
              .round(1).to_string(index=False), flush=True)
        print("\npooled over NIRv levels (mean dead trees per km2):", flush=True)
        for g, gm in groups.items():
            print(f"  {g:<34} {int(gm.sum()):>7,} cells: " + ", ".join(f"{y} {nn[y][gm].mean():.0f}" for y in YEARS),
                  flush=True)
    df = pd.read_csv(csv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": L.MUTED, "axes.labelcolor": L.INK,
                         "xtick.color": L.MUTED, "ytick.color": L.MUTED, "text.color": L.INK})
    L.OUT_PREFIX = os.path.join(OUT, f"or_1km_stable_nirv_by_level{a.tag}")
    L.UNIT, L.CELL = "km² cell", "km²"
    L.NIRV_DESC = "peak-summer (Jul–Aug median)" if a.nirv_band == "summer" else "date-matched"
    L.SCALE_NOTE = (f"; dead-tree margin per km²; 1 km cells with ≥ {a.min_valid} valid hectares" +
                    (f"; hectares with NLCD 1985 forest ≥ {a.forest_min:g}" if a.forest_min > 0 else ""))
    L.plot_means(df, a, plt)
    L.plot_grid(df, a, plt, "sd")
    L.plot_grid(df, a, plt, "pct")


def build_1km(a):
    import rasterio
    from rasterio.transform import from_origin
    s = rasterio.open(STACK)
    d = list(s.descriptions)
    r = lambda b: s.read(d.index(b) + 1)
    x0, y1 = s.transform.c, s.transform.f
    X0, Y1 = np.floor(x0 / 1000) * 1000, np.ceil(y1 / 1000) * 1000
    pc, pr = int(round((x0 - X0) / 100)), int(round((Y1 - y1) / 100))
    H, W = s.height + pr, s.width + pc
    H2, W2 = -(-H // K) * K, -(-W // K) * K

    def pad(arr):
        out = np.full((H2, W2), np.nan, np.float32)
        out[pr:pr + s.height, pc:pc + s.width] = arr
        return out

    nraw = [pad(r(f"n_trees_{y}")) for y in YEARS]
    valid = np.all([np.isfinite(x) for x in nraw], axis=0)
    if a.forest_min > 0:
        from rasterio.windows import from_bounds
        with rasterio.open(FOREST85) as fs:
            win = from_bounds(*s.bounds, transform=fs.transform).round_offsets().round_lengths()
            ff = fs.read(1, window=win, boundless=True, fill_value=np.nan)
        assert ff.shape == (s.height, s.width), ff.shape
        before = int(valid.sum())
        valid &= np.nan_to_num(pad(ff), nan=-1) >= a.forest_min
        print(f"NLCD 1985 forest >= {a.forest_min:g}: {int(valid.sum()):,} of {before:,} valid hectares kept", flush=True)
    blk = lambda arr: arr.reshape(H2 // K, K, W2 // K, K)
    nvalid = blk(valid.astype(np.float32)).sum(axis=(1, 3))
    n, v = [], []
    for i, y in enumerate(YEARS):
        x = np.where(valid, nraw[i], np.nan)
        with np.errstate(invalid="ignore"):
            n.append(np.nanmean(blk(x), axis=(1, 3)) * 100)
            vv = np.where(valid, pad(r(f"nirv_{a.nirv_band}_{y}")), np.nan)
            cnt = blk(np.isfinite(vv).astype(np.float32)).sum(axis=(1, 3))
            m = np.nanmean(blk(vv), axis=(1, 3))
        v.append(np.where(cnt >= 0.5 * nvalid, m, np.nan))
    n, v = np.stack(n), np.stack(v)
    tf = from_origin(X0, Y1, 1000, 1000)
    prof = dict(driver="GTiff", width=W2 // K, height=H2 // K, count=2 * len(YEARS) + 1, dtype="float32",
                crs="EPSG:5070", transform=tf, nodata=np.nan, compress="deflate", predictor=3)
    stack_out = os.path.join(OUT, f"or_stack_1km{a.tag}.tif")
    with rasterio.open(stack_out, "w", **prof) as o:
        k = 1
        for i, y in enumerate(YEARS):
            o.write(n[i].astype(np.float32), k); o.set_band_description(k, f"n_km2_{y}"); k += 1
        for i, y in enumerate(YEARS):
            o.write(v[i].astype(np.float32), k); o.set_band_description(k, f"nirv_{y}"); k += 1
        o.write(nvalid.astype(np.float32), k); o.set_band_description(k, "n_valid_ha")
    print(f"wrote {stack_out} ({W2 // K} x {H2 // K})", flush=True)
    return n, v, nvalid, tf


def matrix(dn, dv, a):
    tm, vm = a.tree_margin, a.nirv_margin
    tr = {"increase": dn > tm, "stable": np.abs(dn) <= tm, "decrease": dn < -tm}
    nv = {"NIRv increase": dv > vm, "NIRv no change": np.abs(dv) <= vm, "NIRv decrease": dv < -vm}
    print(f"\n3x3 matrix, 1 km cells, {a.y0} -> {a.y1}: dead trees (±{tm:g}/km²) x {a.nirv_band} NIRv (±{vm:g}); "
          f"count (row %)", flush=True)
    print(f"{'':<22}" + "".join(f"{c:>24}" for c in nv) + f"{'total':>12}", flush=True)
    for t, tmask in tr.items():
        cells = "".join(f"{int((tmask & m).sum()):>14,} ({(tmask & m).sum() / max(tmask.sum(), 1):5.1%})" for m in nv.values())
        print(f"dead trees {t:<11}" + cells + f"{int(tmask.sum()):>12,}", flush=True)


if __name__ == "__main__":
    main()
