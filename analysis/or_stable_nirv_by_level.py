#!/usr/bin/env python3
"""
One-off analysis: or_stable_nirv_trajectory.py split by NIRv level. Do the dead-tree trends on
Oregon hectares with stable date-matched NIRv (|change y0 -> y1| <= --nirv_margin) hold across
canopy types, or are they driven by one level (e.g. stable but low-NIRv, sparse hectares)?

NIRv level of a hectare = its mean date-matched NIRv over the five NAIP years; the stable-NIRv
hectares are cut into terciles (equal hectare counts; cut-points printed and in the CSV) ->
Low / Medium / High. Within each level the dead-tree groups are as before (All, increased
> +5, stable +-5, decreased < -5, change y0 -> y1).

Outputs in /scratch/rxv7nr/naip_pc/_analysis/or_timeseries:
  or_stable_nirv_by_level.csv       one row per level x group x year: nirv_level, nirv_lo, nirv_hi,
                                    group, year, hectares, mean, std, median, p10, p25, p75, p90,
                                    share_ge1, share_ge50, total, nirv_mean
  or_stable_nirv_by_level.png       one panel per NIRv level, mean line per group
  or_stable_nirv_by_level_sd.png    grid (rows NIRv level, columns group): mean +-1 SD / +-0.5 SD
  or_stable_nirv_by_level_pct.png   same grid: median, 25-75th and 10-90th percentile bands
Default NIRv margin 0.03 (68 % of hectares with no dead trees in 2012 and 2022 change by <= 0.03 at 1 ha;
or_nirv_change_classes.py prints the distribution). Outputs carry the margin, e.g. _m0p03 (files without it
are earlier 0.02 runs).
Options (outputs get a suffix, e.g. or_stable_nirv_by_level_forest1985_summer_m0p03.csv; earlier runs are kept):
  --forest_min 0.5   drop hectares whose NLCD 1985 forest share is < 0.5 or missing -> suffix _forest1985
  --nirv_band summer use the summer NIRv of step 12 (median of clear Landsat observations 1 Jul - 31 Aug of
                     each NAIP year) for both the stability test and the NIRv level -> suffix _summer
--replot redraws from the CSV. R version: or_stable_nirv_by_level.R. Run through sbatch.
"""
import argparse
import os

import numpy as np

D = "/scratch/rxv7nr/naip_pc/_analysis/or_timeseries"
STACK = os.path.join(D, "or_stack_2012_2014_2016_2020_2022.tif")
FOREST85 = "/scratch/rxv7nr/naip_pc/_merged/forest_frac_nlcd1985_grid_target_states_100m.tif"
YEARS = [2012, 2014, 2016, 2020, 2022]
LEVELS = ["High NIRv", "Medium NIRv", "Low NIRv"]
INK, MUTED, GRID, SURF = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
COLORS = [INK, "#e07b28", "#2a78d6", "#1a9e77"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--y0", type=int, default=2012)
    ap.add_argument("--y1", type=int, default=2022)
    ap.add_argument("--nirv_margin", type=float, default=0.03)
    ap.add_argument("--tree_margin", type=float, default=5)
    ap.add_argument("--forest_min", type=float, default=0, help="NLCD 1985 forest share; 0 = no mask")
    ap.add_argument("--nirv_band", choices=["matched", "summer"], default="matched")
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args()
    import pandas as pd
    global OUT_PREFIX, NIRV_DESC, SCALE_NOTE
    tag = ("_forest1985" if a.forest_min > 0 else "") + ("_summer" if a.nirv_band == "summer" else "") + \
        f"_m{a.nirv_margin:g}".replace(".", "p")
    csv = os.path.join(D, f"or_stable_nirv_by_level{tag}.csv")
    OUT_PREFIX = os.path.join(D, f"or_stable_nirv_by_level{tag}")
    NIRV_DESC = "peak-summer (Jul–Aug median)" if a.nirv_band == "summer" else "date-matched"
    if a.forest_min > 0:
        SCALE_NOTE = f"; hectares with NLCD 1985 forest ≥ {a.forest_min:g}"
    if not a.replot:
        import rasterio
        s = rasterio.open(STACK)
        d = list(s.descriptions)
        r = lambda b: s.read(d.index(b) + 1)
        nb = a.nirv_band
        dv = r(f"nirv_{nb}_{a.y1}") - r(f"nirv_{nb}_{a.y0}")
        ok = np.isfinite(dv)
        if a.forest_min > 0:
            from rasterio.windows import from_bounds
            with rasterio.open(FOREST85) as fs:
                win = from_bounds(*s.bounds, transform=fs.transform).round_offsets().round_lengths()
                ff = fs.read(1, window=win, boundless=True, fill_value=np.nan)
            assert ff.shape == (s.height, s.width), ff.shape
            before = int(ok.sum())
            ok &= np.nan_to_num(ff, nan=-1) >= a.forest_min
            print(f"NLCD 1985 forest >= {a.forest_min:g}: {int(ok.sum()):,} of {before:,} hectares kept", flush=True)
        n0, n1 = r(f"n_trees_{a.y0}"), r(f"n_trees_{a.y1}")
        quiet = ok & (n0 == 0) & (n1 == 0)
        q = np.abs(dv[quiet])
        print(f"NIRv ({nb}) noise, |change {a.y0}->{a.y1}| on {quiet.sum():,} hectares with 0 dead trees both years: "
              f"p50 {np.percentile(q, 50):.4f}, p68 {np.percentile(q, 68):.4f}, p90 {np.percentile(q, 90):.4f}", flush=True)
        stable = ok & (np.abs(dv) <= a.nirv_margin)
        n = {y: r(f"n_trees_{y}")[stable].astype(np.float64) for y in YEARS}
        lvl_v = np.nanmean(np.stack([r(f"nirv_{nb}_{y}")[stable] for y in YEARS]), axis=0)
        q1, q2 = np.nanpercentile(lvl_v, [100 / 3, 200 / 3])
        lo, hi = float(np.nanmin(lvl_v)), float(np.nanmax(lvl_v))
        levels = {"High NIRv": (lvl_v > q2, q2, hi), "Medium NIRv": ((lvl_v > q1) & (lvl_v <= q2), q1, q2),
                  "Low NIRv": (lvl_v <= q1, lo, q1)}
        dn = n[a.y1] - n[a.y0]
        tm = a.tree_margin
        groups = {"All stable-NIRv hectares": np.ones(dn.size, bool),
                  f"Dead trees increased (> +{tm:g})": dn > tm,
                  f"Dead trees stable (±{tm:g})": np.abs(dn) <= tm,
                  f"Dead trees decreased (< −{tm:g})": dn < -tm}
        rows = []
        for lv, (lm, l0, l1) in levels.items():
            for g, gm in groups.items():
                m = lm & gm
                for y in YEARS:
                    x = n[y][m]
                    rows.append(dict(nirv_level=lv, nirv_lo=l0, nirv_hi=l1, group=g, year=y, hectares=int(m.sum()),
                                     mean=x.mean(), std=x.std(ddof=1), median=np.median(x),
                                     p10=np.percentile(x, 10), p25=np.percentile(x, 25), p75=np.percentile(x, 75),
                                     p90=np.percentile(x, 90), share_ge1=np.mean(x >= 1), share_ge50=np.mean(x >= 50),
                                     total=x.sum(), nirv_mean=float(np.nanmean(lvl_v[m])),
                                     nirv_band=nb, forest_min=a.forest_min, nirv_margin=a.nirv_margin))
        df = pd.DataFrame(rows)
        df.to_csv(csv, index=False, float_format="%.6g")
        pd.set_option("display.width", 220)
        print(f"stable {nb} NIRv {a.y0}->{a.y1}: {int(stable.sum()):,} hectares; tercile cut-points of mean NIRv "
              f"{q1:.4f}, {q2:.4f}", flush=True)
        print(df[["nirv_level", "group", "year", "hectares", "mean", "median", "p25", "p75", "p90"]]
              .round(2).to_string(index=False), flush=True)
    df = pd.read_csv(csv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    plot_means(df, a, plt)
    plot_grid(df, a, plt, "sd")
    plot_grid(df, a, plt, "pct")


# Plot settings; or_1km_stable_nirv.py overrides these to reuse the figures at 1 km.
OUT_PREFIX = os.path.join(D, "or_stable_nirv_by_level")
UNIT = "hectare"         # y-axis "dead trees per <UNIT>"
CELL = "ha"              # count label in panels
SCALE_NOTE = ""          # appended to the subtitle
NIRV_DESC = "date-matched"  # which Landsat NIRv


def short(g):
    return g.split(" (")[0].replace("All stable-NIRv hectares", "All")


def level_label(sub):
    return f"{sub.nirv_level.iloc[0]} (mean NIRv {sub.nirv_lo.iloc[0]:.3f}–{sub.nirv_hi.iloc[0]:.3f})"


def style(ax):
    ax.set_facecolor(SURF)
    ax.set_xticks(YEARS); ax.set_xticklabels([str(y) if y != 2014 else "" for y in YEARS])
    ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot_means(df, a, plt):
    groups = list(dict.fromkeys(df.group))
    fig, axs = plt.subplots(1, 3, figsize=(14, 5), sharey=True, facecolor=SURF)
    top = df["mean"].max() * 1.12
    for ax, lv in zip(axs, LEVELS):
        sl = df[df.nirv_level == lv]
        ends = []
        for g, c in zip(groups, COLORS):
            sub = sl[sl.group == g]
            ax.plot(sub.year, sub["mean"], color=c, lw=3 if g.startswith("All") else 2, marker="o", ms=6, mec=SURF, mew=1.8)
            last = sub.iloc[-1]
            ends.append([float(last["mean"]), f"{short(g)}\n{int(last.hectares):,} {CELL}"])
        ends.sort()                                   # spread end labels so they do not overlap
        gap = top * 0.085
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
        for yv, txt in ends:
            ax.text(YEARS[-1] + 0.6, yv, txt, va="center", fontsize=8, color=INK)
        style(ax)
        ax.set_xlim(YEARS[0] - 0.5, YEARS[-1] + 4.5)
        ax.set_ylim(0, top)
        ax.set_xlabel("NAIP year")
        ax.set_title(level_label(sl), loc="left", fontsize=10.5, fontweight="bold")
    axs[0].set_ylabel(f"Mean dead trees per {UNIT}")
    fig.suptitle(f"OR: dead trees on {UNIT}s with stable NIRv {a.y0}–{a.y1}, by NIRv level", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, f"{NIRV_DESC[0].upper() + NIRV_DESC[1:]} NIRv change within ±{a.nirv_margin:g}; NIRv level = terciles of each {UNIT}'s mean "
             f"NIRv over the five years; lines split by dead-tree change {a.y0}→{a.y1}{SCALE_NOTE}", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    png = OUT_PREFIX + ".png"
    fig.savefig(png, dpi=200, facecolor=SURF)
    print(f"wrote {png}", flush=True)


def plot_grid(df, a, plt, kind):
    groups = list(dict.fromkeys(df.group))
    fig, axs = plt.subplots(3, 4, figsize=(14, 11), sharey=True, sharex=True, facecolor=SURF)
    top = float((df["mean"] + df["std"]).max() if kind == "sd" else df["p90"].max()) * 1.08
    for i, lv in enumerate(LEVELS):
        for j, (g, c) in enumerate(zip(groups, COLORS)):
            ax = axs[i, j]
            sub = df[(df.nirv_level == lv) & (df.group == g)]
            if kind == "sd":
                mu, sd = sub["mean"].to_numpy(), sub["std"].to_numpy()
                ax.fill_between(sub.year, np.maximum(mu - sd, 0), mu + sd, color=c, alpha=0.15, lw=0, label="±1 SD")
                ax.fill_between(sub.year, np.maximum(mu - sd / 2, 0), mu + sd / 2, color=c, alpha=0.30, lw=0, label="±0.5 SD")
                line, lab, fmt = mu, "Mean", "{:.1f}"
            else:
                ax.fill_between(sub.year, sub.p10, sub.p90, color=c, alpha=0.15, lw=0, label="10th–90th pct")
                ax.fill_between(sub.year, sub.p25, sub.p75, color=c, alpha=0.30, lw=0, label="25th–75th pct")
                line, lab, fmt = sub["median"].to_numpy(), "Median", "{:.0f}"
            ax.plot(sub.year, line, color=c, lw=2.2, marker="o", ms=5.5, mec=SURF, mew=1.6, label=lab)
            for x, v in zip(sub.year, line):
                ax.annotate(fmt.format(v), (x, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=INK)
            style(ax)
            ax.set_ylim(0, top)
            ax.text(0, 1.03, f"{int(sub.hectares.iloc[0]):,} {CELL}", transform=ax.transAxes, color=MUTED, fontsize=8)
            if i == 0:
                ax.set_title(f"{short(g)}\n", loc="left", fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{lv}\nmean NIRv {sub.nirv_lo.iloc[0]:.3f}–{sub.nirv_hi.iloc[0]:.3f}\n\nDead trees per {UNIT}",
                              fontsize=9.5)
            if i == 2:
                ax.set_xlabel("NAIP year")
    axs[0, 0].legend(frameon=False, loc="upper left", fontsize=8)
    what = "mean ± 1 SD and ± 0.5 SD" if kind == "sd" else "median with 25th–75th and 10th–90th percentile bands"
    fig.suptitle(f"OR: dead trees on {UNIT}s with stable NIRv {a.y0}–{a.y1} by NIRv level, {what}", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.953, f"Rows: terciles of each {UNIT}'s mean {NIRV_DESC} NIRv (change within ±{a.nirv_margin:g}); "
             f"columns: dead-tree change {a.y0}→{a.y1} (±{a.tree_margin:g})" +
             (f"; SD across {UNIT}s, bands cut at 0" if kind == "sd" else f"; percentiles across {UNIT}s") + SCALE_NOTE,
             color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    png = f"{OUT_PREFIX}_{kind}.png"
    fig.savefig(png, dpi=200, facecolor=SURF)
    print(f"wrote {png}", flush=True)


if __name__ == "__main__":
    main()
