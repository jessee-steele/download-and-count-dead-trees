#!/usr/bin/env python3
"""
One-off analysis: individual dead-tree trajectories for a random sample of hectares in each
group of or_stable_nirv_trajectory.py (Oregon hectares with date-matched NIRv within
+-0.02 from 2012 to 2022, split by dead-tree change 2012 -> 2022 at +-5).

For each group (All, increased, stable, decreased) --n hectares (default 500) are drawn at
random without replacement (numpy seed --seed). The "All" sample is drawn independently from all
stable-NIRv hectares, so it can share hectares with the other samples.

Outputs in /scratch/rxv7nr/naip_pc/_analysis/or_timeseries:
  or_stable_nirv_spaghetti.csv   long format: group, hectare_id (row_col on the stack grid),
                                 x, y (cell centre, EPSG:5070), year, n_trees, nirv_matched
  or_stable_nirv_spaghetti.png   one panel per group: a thin line per hectare, the sample mean bold
Run through sbatch (or_stable_nirv_spaghetti.sbatch). R version: or_stable_nirv_spaghetti.R.
"""
import argparse
import os

import numpy as np

D = "/scratch/rxv7nr/naip_pc/_analysis/or_timeseries"
STACK = os.path.join(D, "or_stack_2012_2014_2016_2020_2022.tif")
YEARS = [2012, 2014, 2016, 2020, 2022]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--nirv_margin", type=float, default=0.02)
    ap.add_argument("--tree_margin", type=float, default=5)
    ap.add_argument("--replot", action="store_true", help="Redraw the PNG from the existing CSV")
    a = ap.parse_args()
    if a.replot:
        import pandas as pd
        df = pd.read_csv(os.path.join(D, "or_stable_nirv_spaghetti.csv"))
        plot(df, list(dict.fromkeys(df.group)), a, os.path.join(D, "or_stable_nirv_spaghetti.png"))
        return

    import pandas as pd
    import rasterio
    s = rasterio.open(STACK)
    d = list(s.descriptions)
    r = lambda b: s.read(d.index(b) + 1)
    dv = r("nirv_matched_2022") - r("nirv_matched_2012")
    rows, cols = np.nonzero(np.isfinite(dv) & (np.abs(dv) <= a.nirv_margin))
    n = {y: r(f"n_trees_{y}")[rows, cols] for y in YEARS}
    v = {y: r(f"nirv_matched_{y}")[rows, cols] for y in YEARS}
    dn = n[2022] - n[2012]
    tm = a.tree_margin
    groups = {"All": np.ones(dn.size, bool),
              f"Dead trees increased (> +{tm:g})": dn > tm,
              f"Dead trees stable (±{tm:g})": np.abs(dn) <= tm,
              f"Dead trees decreased (< −{tm:g})": dn < -tm}
    rng = np.random.default_rng(a.seed)
    recs = []
    for g, m in groups.items():
        idx = rng.choice(np.flatnonzero(m), size=min(a.n, int(m.sum())), replace=False)
        for i in idx:
            x, y = s.transform * (cols[i] + 0.5, rows[i] + 0.5)
            for yr in YEARS:
                recs.append(dict(group=g, group_hectares=int(m.sum()), hectare_id=f"{rows[i]}_{cols[i]}",
                                 x=round(x, 1), y=round(y, 1), year=yr, n_trees=float(n[yr][i]),
                                 nirv_matched=float(v[yr][i])))
        print(f"{g}: {int(m.sum()):,} hectares, sampled {len(idx)}", flush=True)
    df = pd.DataFrame(recs)
    csv = os.path.join(D, "or_stable_nirv_spaghetti.csv")
    df.to_csv(csv, index=False, float_format="%.6g")
    print(f"wrote {csv} ({len(df):,} rows)", flush=True)
    print(df.groupby(["group", "year"])["n_trees"].agg(["mean", "median", "max"]).round(2).to_string(), flush=True)
    plot(df, list(groups), a, os.path.join(D, "or_stable_nirv_spaghetti.png"))


def plot(df, groups, a, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, surf = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
    colors = [ink, "#e07b28", "#2a78d6", "#1a9e77"]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.8), sharey=True, facecolor=surf)
    for ax, g, c in zip(axs, groups, colors):
        sub = df[df.group == g]
        ax.set_facecolor(surf)
        wide = sub.pivot(index="hectare_id", columns="year", values="n_trees")
        for _, row in wide.iterrows():
            ax.plot(wide.columns, row.to_numpy(), color=c, lw=0.5, alpha=0.18)
        mu = wide.mean()
        ax.plot(mu.index, mu.to_numpy(), color=surf, lw=4.5)          # halo
        ax.plot(mu.index, mu.to_numpy(), color=ink, lw=2.4, marker="o", ms=5, mec=surf, mew=1.5, label="Sample mean")
        name = g.split(" (")[0]
        ax.set_title(f"{name}\n", loc="left", fontsize=11, fontweight="bold")
        ax.text(0, 1.02, f"{len(wide)} of {int(sub.group_hectares.iloc[0]):,} ha" + ("" if g == "All" else f" · {g[g.index('('):]}"),
                transform=ax.transAxes, color=muted, fontsize=8.5)
        ax.set_xticks(YEARS); ax.set_xticklabels([str(y) if y != 2014 else "" for y in YEARS])
        ax.set_xlabel("NAIP year")
        ax.grid(color=grid, linewidth=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylim(bottom=0)
    axs[0].set_ylabel("Dead trees per hectare (n_trees)")
    axs[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle(f"OR: individual hectares with stable NIRv 2012–2022, {a.n} random hectares per group",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, f"One line per hectare; bold = mean of the sampled hectares; date-matched NIRv change within "
             f"±{a.nirv_margin:g}; groups by dead-tree change 2012→2022; random seed {a.seed}", color=muted, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(png, dpi=200, facecolor=surf)
    print(f"wrote {png}", flush=True)


if __name__ == "__main__":
    main()
