#!/usr/bin/env python3
"""
One-off analysis: Oregon dead trees and Landsat NIRv/SAVI tracked on the same hectares across
NAIP years (default 2012, 2014, 2016, 2020, 2022).

Inputs per year (all on the snapped 100 m EPSG:5070 hectare grid, extents differ by year):
  <ST_YEAR>/hectares/hectares_OR_<Y>_watermasked.tif   (steps 7 -> 13 -> 14; water_frac >= 0.75 -> NaN)
  <ST_YEAR>/landsat_vi/landsat_vi_OR_<Y>.tif            (step 12)
Common hectares: inside the Oregon boundary (cell centre in the Census 2025 polygon), with a
dead-tree value (water mask applied) AND a peak-summer NIRv in EVERY year. The date-matched
bands are kept as they are (NaN in a few OR 2012 hectares: Landsat 7 SLC-off gaps).

Outputs in --out_dir (default /scratch/rxv7nr/naip_pc/_analysis/or_timeseries):
  or_stack_<years>.tif   float32, NaN outside the common hectares; bands
                         <var>_<Y> for var in n_trees, n_trees_conf50, conf_mean*, acq_doy,
                         nirv_summer, nirv_matched, savi_summer, savi_matched, mean_dt_days, oli_frac_matched
                         (*conf_mean only if the hectare map has it), plus forest_frac (NLCD 2008) and water_frac
  or_timeseries_summary.csv   per year over the common hectares: hectares, total / mean / median
                         dead trees, share with >= 1 / >= 50 dead trees, mean / median / p25 / p75 of
                         the NIRv and SAVI bands, matched-NIRv coverage
  or_timeseries.png      dead trees per hectare and NIRv by year (same hectares)
Run through sbatch (or_timeseries_stack.sbatch).
"""
import argparse
import os
import time

import numpy as np

ROOT = "/scratch/rxv7nr/naip_pc"
STATES = os.path.join(ROOT, "_reference", "state_boundaries", "target_states_cb2025_5070.shp")
HVARS = ["n_trees", "n_trees_conf50", "conf_mean", "acq_doy"]
VVARS = ["nirv_summer", "nirv_matched", "savi_summer", "savi_matched", "mean_dt_days", "oli_frac_matched"]


def read_on(src, band, x0, y1, W, H):
    """Read a named band onto the common grid window (top-left x0, y1; W x H cells), NaN outside."""
    from rasterio.windows import Window
    d = list(src.descriptions)
    if band not in d:
        return None
    c = int(round((x0 - src.transform.c) / 100.0))
    r = int(round((src.transform.f - y1) / 100.0))
    return src.read(d.index(band) + 1, window=Window(c, r, W, H), boundless=True, fill_value=np.nan).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="OR")
    ap.add_argument("--years", default="2012,2014,2016,2020,2022")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "_analysis", "or_timeseries"))
    a = ap.parse_args()

    import geopandas as gpd
    import pandas as pd
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin

    t0 = time.time()
    st, years = a.state.upper(), [int(y) for y in a.years.split(",")]
    os.makedirs(a.out_dir, exist_ok=True)
    H_ = {y: rasterio.open(os.path.join(ROOT, f"{st}_{y}", "hectares", f"hectares_{st}_{y}_watermasked.tif")) for y in years}
    V_ = {y: rasterio.open(os.path.join(ROOT, f"{st}_{y}", "landsat_vi", f"landsat_vi_{st}_{y}.tif")) for y in years}
    for s in list(H_.values()) + list(V_.values()):
        assert s.crs.to_epsg() == 5070 and abs(s.transform.a - 100) < 1e-6
        assert abs((s.transform.c / 100) - round(s.transform.c / 100)) < 1e-6, "grid not snapped to 100 m"
    # intersection of the yearly extents (a common hectare must exist in every year)
    x0 = max(s.transform.c for s in H_.values()); y1 = min(s.transform.f for s in H_.values())
    x1 = min(s.transform.c + 100 * s.width for s in H_.values()); y0 = max(s.transform.f - 100 * s.height for s in H_.values())
    W, H = int(round((x1 - x0) / 100)), int(round((y1 - y0) / 100))
    tr = from_origin(x0, y1, 100, 100)
    g = gpd.read_file(STATES)
    poly = g.loc[g["STUSPS"] == st].to_crs(5070).geometry.iloc[0]
    inside = ~geometry_mask([poly], out_shape=(H, W), transform=tr, all_touched=False)
    print(f"{st} {years}: common grid {W} x {H}; cells inside {st} {inside.sum():,}", flush=True)

    data, names = {}, []
    common = inside.copy()
    for y in years:
        for v in HVARS:
            arr = read_on(H_[y], v, x0, y1, W, H)
            if arr is not None:
                data[f"{v}_{y}"] = arr
        for v in VVARS:
            data[f"{v}_{y}"] = read_on(V_[y], v, x0, y1, W, H)
        ok_y = np.isfinite(data[f"n_trees_{y}"]) & np.isfinite(data[f"nirv_summer_{y}"])
        print(f"  {y}: hectares with dead trees and summer NIRv inside {st}: {(ok_y & inside).sum():,}", flush=True)
        common &= ok_y
    data["forest_frac"] = read_on(H_[years[-1]], "forest_frac", x0, y1, W, H)
    data["water_frac"] = read_on(H_[years[-1]], "water_frac", x0, y1, W, H)
    n_common = int(common.sum())
    print(f"common hectares (all {len(years)} years, inside {st}): {n_common:,} ({time.time() - t0:.0f}s)", flush=True)

    # summary per year over the common hectares
    rows = []
    for y in years:
        n = data[f"n_trees_{y}"][common].astype(np.float64)
        r = dict(year=y, hectares=n_common, dead_trees_total=n.sum(), dead_trees_mean_per_ha=n.mean(),
                 dead_trees_median_per_ha=np.median(n), share_ha_ge1=np.mean(n >= 1), share_ha_ge50=np.mean(n >= 50),
                 dead_trees_conf50_total=float(np.nansum(data[f"n_trees_conf50_{y}"][common])),
                 acq_doy_median=float(np.nanmedian(data[f"acq_doy_{y}"][common])))
        for v in ["nirv_summer", "nirv_matched", "savi_summer", "savi_matched"]:
            x = data[f"{v}_{y}"][common]
            f = x[np.isfinite(x)].astype(np.float64)
            r.update({f"{v}_mean": f.mean(), f"{v}_median": np.median(f), f"{v}_p25": np.percentile(f, 25),
                      f"{v}_p75": np.percentile(f, 75), f"{v}_coverage": f.size / n_common})
        r["oli_frac_matched_mean"] = float(np.nanmean(data[f"oli_frac_matched_{y}"][common]))
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(a.out_dir, "or_timeseries_summary.csv"), index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    print(summ.round(4).T.to_string(), flush=True)

    # stack
    names = list(data)
    out = os.path.join(a.out_dir, f"or_stack_{'_'.join(map(str, years))}.tif")
    prof = dict(driver="GTiff", width=W, height=H, count=len(names), dtype="float32", nodata=np.nan, crs="EPSG:5070",
                transform=tr, compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256, bigtiff="IF_SAFER")
    with rasterio.open(out + ".part.tif", "w", **prof) as dst:
        for i, k in enumerate(names):
            arr = np.where(common, data[k], np.nan).astype(np.float32)
            dst.write(arr, i + 1)
            f = arr[np.isfinite(arr)]
            if f.size:
                dst.update_tags(i + 1, STATISTICS_MINIMUM=f"{f.min():.6g}", STATISTICS_MAXIMUM=f"{f.max():.6g}",
                                STATISTICS_MEAN=f"{f.mean(dtype=np.float64):.6g}", STATISTICS_STDDEV=f"{f.std(dtype=np.float64):.6g}",
                                STATISTICS_VALID_PERCENT=f"{100.0 * f.size / arr.size:.4g}")
        dst.descriptions = tuple(names)
        dst.update_tags(COMMON_HECTARES=f"inside {st} (cb2025), dead trees (water-masked >= 0.75) and nirv_summer in all of {years}",
                        SOURCES="hectares_<ST>_<Y>_watermasked.tif, landsat_vi_<ST>_<Y>.tif")
    os.replace(out + ".part.tif", out)
    print(f"wrote {out} ({len(names)} bands, {os.path.getsize(out) / 1e6:.0f} MB)", flush=True)
    plot(summ, years, st, n_common, os.path.join(a.out_dir, "or_timeseries.png"))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def plot(s, years, st, n_common, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, surf = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
    blue, orange = "#2a78d6", "#e07b28"     # categorical slots 1, 2
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True, facecolor=surf)
    for ax in (a1, a2):
        ax.set_facecolor(surf); ax.grid(color=grid, linewidth=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a1.plot(s.year, s.dead_trees_mean_per_ha, color=blue, lw=2, marker="o", ms=7, mec=surf, mew=2)
    for x, v in zip(s.year, s.dead_trees_mean_per_ha):
        a1.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, color=ink)
    a1.set_ylabel("Mean dead trees per hectare")
    a1.set_ylim(0, s.dead_trees_mean_per_ha.max() * 1.2)
    for v, c, lab in [("nirv_summer", blue, "Peak summer (Jul–Aug)"), ("nirv_matched", orange, "Matched to NAIP date")]:
        for q in ("p25", "p75"):
            a2.plot(s.year, s[f"{v}_{q}"], color=c, lw=1.1, ls=(0, (4, 3)))
        a2.plot(s.year, s[f"{v}_median"], color=c, lw=2, marker="o", ms=7, mec=surf, mew=2, label=lab)
    a2.set_ylabel("NIRv (solid median; dashed 25th / 75th pct)")
    a2.set_xlabel("NAIP year")
    a2.set_xticks(years)
    a2.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.24), ncol=2)
    fig.suptitle(f"{st}: dead trees and Landsat NIRv on the same {n_common:,} hectares", x=0.02, ha="left", fontsize=12)
    fig.text(0.02, 0.935, "Hectares inside Oregon with a water-masked dead-tree count and summer NIRv in every year",
             color=muted, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(png, dpi=200, facecolor=surf)
    print(f"wrote {png}", flush=True)


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:          # redraw the figure from the summary CSV only
        import pandas as pd
        d = os.path.join(ROOT, "_analysis", "or_timeseries")
        s_ = pd.read_csv(os.path.join(d, "or_timeseries_summary.csv"))
        plot(s_, list(s_.year), "OR", int(s_.hectares.iloc[0]), os.path.join(d, "or_timeseries.png"))
    else:
        main()
