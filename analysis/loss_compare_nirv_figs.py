#!/usr/bin/env python3
"""
Single-panel versions of two loss-comparison figures for one loss window (default 2012-2022):

  <tag>_by_nirv_<window>.png    share of mortality hectares (>= 25 NAIP dead trees) flagged by
                                Hansen GFC or LCMS loss, by summer-NIRv decile (x = decile median NIRv),
                                one line per dead-tree bin; from loss_compare_<tag>_by_nirv_windows.csv
  <tag>_low_nirv_<window>.png   share missed by both products by NIRv tercile, bars per dead-tree bin;
                                from loss_compare_<tag>_low_nirv_windows.csv

Inputs/outputs in /scratch/rxv7nr/naip_pc/_analysis/loss_compare (written by loss_compare.py).
Light (reads small CSVs); R/ggplot2 version: loss_compare_nirv_figs.R.
Usage: loss_compare_nirv_figs.py [--tag OR_2022_forest1985] [--window w10|w5|all] [--year 2022]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = "/scratch/rxv7nr/naip_pc/_analysis/loss_compare"
INK, MUTED, GRID, SURF = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
BLUES = ["#9ec5f0", "#2a78d6", "#0b3d7a"]          # sequential: more dead trees = darker


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="OR_2022_forest1985")
    ap.add_argument("--window", default="w10", choices=["w5", "w10", "all"])
    ap.add_argument("--year", type=int, default=2022)
    a = ap.parse_args()
    wl = {"w5": f"{a.year - 5}–{a.year}", "w10": f"{a.year - 10}–{a.year}", "all": f"any year to {a.year}"}[a.window]
    wf = {"w5": f"{a.year - 5}_{a.year}", "w10": f"{a.year - 10}_{a.year}", "all": f"all_to_{a.year}"}[a.window]
    title_tag = a.tag.replace("_forest1985", " (1985-forest hectares)").replace("_", " ")
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK})

    # 1. flagged share by NIRv decile
    bn = pd.read_csv(os.path.join(D, f"loss_compare_{a.tag}_by_nirv_windows.csv"))
    bn = bn[(bn["product"] == "Either product") & (bn.window == a.window)]
    fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=SURF)
    for (t, s), c in zip(bn.groupby("trees", sort=False), BLUES):
        ax.plot(s.nirv_median, s.share_flagged * 100, color=c, lw=2.2, marker="o", ms=6, mec=SURF, mew=1.4,
                label=f"{t} dead trees/ha")
    style(ax)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Peak-summer NIRv of the hectare (decile medians)")
    ax.set_ylabel("Flagged by Hansen or LCMS loss (%)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title(f"Mortality hectares flagged by a loss product, {wl}", loc="left", fontsize=11.5, pad=30)
    ax.text(0, 1.02, f"{title_tag}; hectares with ≥ 25 NAIP dead trees in NIRv deciles\nflagged = Hansen GFC or LCMS "
            "loss on ≥ 5% of the hectare", transform=ax.transAxes, color=MUTED, fontsize=8)
    fig.tight_layout()
    out = os.path.join(D, f"loss_compare_{a.tag}_by_nirv_{wf}.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    print("wrote", out)

    # 2. missed rate by NIRv tercile
    ln = pd.read_csv(os.path.join(D, f"loss_compare_{a.tag}_low_nirv_windows.csv"))
    ln = ln[(ln.window == a.window) & ~ln.trees.str.startswith("all")]
    terc = ["Low NIRv", "Medium NIRv", "High NIRv"]
    c1, c2 = ln.nirv_cut_low_med.iloc[0], ln.nirv_cut_med_high.iloc[0]
    tl = {"Low NIRv": f"Low NIRv\n≤ {c1:.3f}", "Medium NIRv": f"Medium NIRv\n{c1:.3f}–{c2:.3f}",
          "High NIRv": f"High NIRv\n> {c2:.3f}"}
    bins = list(dict.fromkeys(ln.trees))
    fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=SURF)
    xs, w = np.arange(len(terc)), 0.26
    for i, (t, c) in enumerate(zip(bins, BLUES)):
        s = ln[ln.trees == t].set_index("nirv_tercile").reindex(terc)
        bars = ax.bar(xs + (i - 1) * w, s.missed * 100, width=w - 0.03, color=c, label=f"{t} dead trees/ha")
        for b_, v in zip(bars, s.missed * 100):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.6, f"{v:.0f}%", ha="center", fontsize=7.5, color=INK)
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.set_xticks(xs); ax.set_xticklabels([tl[t] for t in terc])
    ax.set_ylabel("Mortality hectares missed by both products (%)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"Mortality missed by both loss products by NIRv tercile, loss {wl}", loc="left", fontsize=11.5, pad=30)
    ax.text(0, 1.02, f"{title_tag}; NIRv terciles of the hectares with ≥ 25 NAIP dead trees (peak-summer NIRv)\n"
            "missed = no Hansen GFC or LCMS loss on ≥ 5% of the hectare", transform=ax.transAxes, color=MUTED, fontsize=8)
    fig.tight_layout()
    out = os.path.join(D, f"loss_compare_{a.tag}_low_nirv_{wf}.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    print("wrote", out)


if __name__ == "__main__":
    main()
