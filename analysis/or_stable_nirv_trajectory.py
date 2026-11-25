#!/usr/bin/env python3
"""
One-off analysis: dead trees per hectare over the Oregon NAIP years for hectares whose
date-matched NIRv was stable from --y0 to --y1 (|change| <= --nirv_margin, default 0.02 as in
or_change_matrix.py), on the common hectares of or_timeseries_stack.py.

Lines: mean n_trees per year for all stable-NIRv hectares and split by their dead-tree change
y0 -> y1 (increase > +margin, stable within +-margin, decrease < -margin; --tree_margin 5).
Writes <out_dir>/or_stable_nirv_trajectory.csv (per year and group: hectares, mean, std, median,
p75, p90, share >= 1, share >= 50, total), .png, and _sd.png (one panel per group, mean with
+-1 SD and +-0.5 SD bands; bands cut at 0 dead trees) and _pct.png (one panel per group, median with
25th-75th and 10th-90th percentile bands). Run through sbatch.
"""
import argparse
import os

import numpy as np

D = "/scratch/rxv7nr/naip_pc/_analysis/or_timeseries"
STACK = os.path.join(D, "or_stack_2012_2014_2016_2020_2022.tif")
YEARS = [2012, 2014, 2016, 2020, 2022]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--y0", type=int, default=2012)
    ap.add_argument("--y1", type=int, default=2022)
    ap.add_argument("--nirv_margin", type=float, default=0.02)
    ap.add_argument("--tree_margin", type=float, default=5)
    a = ap.parse_args()

    import pandas as pd
    import rasterio
    s = rasterio.open(STACK)
    d = list(s.descriptions)
    r = lambda b: s.read(d.index(b) + 1)
    dv = r(f"nirv_matched_{a.y1}") - r(f"nirv_matched_{a.y0}")
    stable = np.isfinite(dv) & (np.abs(dv) <= a.nirv_margin)
    n = {y: r(f"n_trees_{y}")[stable].astype(np.float64) for y in YEARS}
    dn = n[a.y1] - n[a.y0]
    tm = a.tree_margin
    groups = {"All stable-NIRv hectares": np.ones(dn.size, bool),
              f"Dead trees increased (> +{tm:g})": dn > tm,
              f"Dead trees stable (±{tm:g})": np.abs(dn) <= tm,
              f"Dead trees decreased (< −{tm:g})": dn < -tm}
    rows = []
    for g, m in groups.items():
        for y in YEARS:
            x = n[y][m]
            rows.append(dict(group=g, year=y, hectares=int(m.sum()), mean=x.mean(), std=x.std(ddof=1), median=np.median(x),
                             p10=np.percentile(x, 10), p25=np.percentile(x, 25), p75=np.percentile(x, 75), p90=np.percentile(x, 90), share_ge1=np.mean(x >= 1),
                             share_ge50=np.mean(x >= 50), total=x.sum()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(D, "or_stable_nirv_trajectory.csv"), index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print(f"stable matched NIRv {a.y0}->{a.y1} (|change| <= {a.nirv_margin}): {int(stable.sum()):,} hectares")
    print(df.round(3).to_string(index=False), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, surf = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
    colors = [ink, "#e07b28", "#2a78d6", "#1a9e77"]          # all = ink; categorical slots for the classes
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=surf)
    ax.set_facecolor(surf)
    for (g, m), c in zip(groups.items(), colors):
        sub = df[df.group == g]
        lw = 3 if g.startswith("All") else 2
        ax.plot(sub.year, sub["mean"], color=c, lw=lw, marker="o", ms=7, mec=surf, mew=2)
        last = sub.iloc[-1]
        ax.annotate(f"{g.split(' (')[0].replace('All stable-NIRv hectares', 'All')}\n{int(m.sum()):,} ha",
                    (last.year, last["mean"]), textcoords="offset points", xytext=(10, 0), va="center",
                    fontsize=8.5, color=ink)
        for x, v in (zip(sub.year, sub["mean"]) if g.startswith("All") else []):
            ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color=ink)
    ax.set_xticks(YEARS)
    ax.set_xlim(YEARS[0] - 0.5, YEARS[-1] + 3.2)
    ax.set_ylim(0, df["mean"].max() * 1.15)
    ax.set_xlabel("NAIP year")
    ax.set_ylabel("Mean dead trees per hectare (n_trees)")
    ax.grid(color=grid, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"OR: dead trees on hectares with stable NIRv {a.y0}–{a.y1}\n", loc="left", fontsize=12)
    ax.text(0, 1.015, f"{int(stable.sum()):,} hectares with date-matched NIRv change within ±{a.nirv_margin:g}; "
            f"lines split by dead-tree change {a.y0}→{a.y1}", transform=ax.transAxes, color=muted, fontsize=8.5)
    fig.tight_layout()
    png = os.path.join(D, "or_stable_nirv_trajectory.png")
    fig.savefig(png, dpi=200, facecolor=surf)
    print(f"wrote {png}", flush=True)
    plot_sd(df, groups, colors, a, int(stable.sum()), plt)
    plot_pct(df, groups, colors, a, int(stable.sum()), plt)


def plot_sd(df, groups, colors, a, n_stable, plt):
    """Small multiples: one panel per group, mean +-1 SD (light) and +-0.5 SD (darker), shared y."""
    ink, muted, grid, surf = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True, facecolor=surf)
    top = float((df["mean"] + df["std"]).max()) * 1.05
    for ax, (g, m), c in zip(axs, groups.items(), colors):
        sub = df[df.group == g]
        ax.set_facecolor(surf)
        mu, sd = sub["mean"].to_numpy(), sub["std"].to_numpy()
        ax.fill_between(sub.year, np.maximum(mu - sd, 0), mu + sd, color=c, alpha=0.15, lw=0, label="±1 SD")
        ax.fill_between(sub.year, np.maximum(mu - sd / 2, 0), mu + sd / 2, color=c, alpha=0.30, lw=0, label="±0.5 SD")
        ax.plot(sub.year, mu, color=c, lw=2.2, marker="o", ms=6, mec=surf, mew=1.8, label="Mean")
        for x, v in zip(sub.year, mu):
            ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=ink)
        name = g.split(" (")[0].replace("All stable-NIRv hectares", "All")
        ax.set_title(f"{name}\n", loc="left", fontsize=11, fontweight="bold")
        ax.text(0, 1.02, f"{int(m.sum()):,} ha" + ("" if name == "All" else f" · {g[g.index('('):]}"),
                transform=ax.transAxes, color=muted, fontsize=8.5)
        ax.set_xticks(YEARS); ax.set_xticklabels([str(y) if y != 2014 else "" for y in YEARS])
        ax.set_ylim(0, top)
        ax.set_xlabel("NAIP year")
        ax.grid(color=grid, linewidth=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Dead trees per hectare (n_trees)")
    axs[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle(f"OR: dead trees on hectares with stable NIRv {a.y0}–{a.y1}, mean ± 1 SD and ± 0.5 SD", x=0.01,
                 ha="left", fontsize=12)
    fig.text(0.01, 0.905, f"{n_stable:,} hectares with date-matched NIRv change within ±{a.nirv_margin:g}; "
             "panels split by dead-tree change 2012→2022; SD across hectares (bands cut at 0)", color=muted, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    png = os.path.join(D, "or_stable_nirv_trajectory_sd.png")
    fig.savefig(png, dpi=200, facecolor=surf)
    print(f"wrote {png}", flush=True)



def plot_pct(df, groups, colors, a, n_stable, plt):
    """Small multiples: median with 25th-75th (darker) and 10th-90th (light) percentile bands, shared y."""
    ink, muted, grid, surf = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True, facecolor=surf)
    top = float(df["p90"].max()) * 1.08
    for ax, (g, m), c in zip(axs, groups.items(), colors):
        sub = df[df.group == g]
        ax.set_facecolor(surf)
        ax.fill_between(sub.year, sub.p10, sub.p90, color=c, alpha=0.15, lw=0, label="10th–90th pct")
        ax.fill_between(sub.year, sub.p25, sub.p75, color=c, alpha=0.30, lw=0, label="25th–75th pct")
        ax.plot(sub.year, sub["median"], color=c, lw=2.2, marker="o", ms=6, mec=surf, mew=1.8, label="Median")
        for x, v in zip(sub.year, sub["median"]):
            ax.annotate(f"{v:.0f}", (x, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=ink)
        name = g.split(" (")[0].replace("All stable-NIRv hectares", "All")
        ax.set_title(f"{name}\n", loc="left", fontsize=11, fontweight="bold")
        ax.text(0, 1.02, f"{int(m.sum()):,} ha" + ("" if name == "All" else f" · {g[g.index('('):]}"),
                transform=ax.transAxes, color=muted, fontsize=8.5)
        ax.set_xticks(YEARS); ax.set_xticklabels([str(y) if y != 2014 else "" for y in YEARS])
        ax.set_ylim(0, top)
        ax.set_xlabel("NAIP year")
        ax.grid(color=grid, linewidth=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Dead trees per hectare (n_trees)")
    axs[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle(f"OR: dead trees on hectares with stable NIRv {a.y0}–{a.y1}, median with percentile bands", x=0.01,
                 ha="left", fontsize=12)
    fig.text(0.01, 0.905, f"{n_stable:,} hectares with date-matched NIRv change within ±{a.nirv_margin:g}; "
             "panels split by dead-tree change 2012→2022; dark band 25th–75th, light band 10th–90th percentile across hectares",
             color=muted, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    png = os.path.join(D, "or_stable_nirv_trajectory_pct.png")
    fig.savefig(png, dpi=200, facecolor=surf)
    print(f"wrote {png}", flush=True)


if __name__ == "__main__":
    main()
