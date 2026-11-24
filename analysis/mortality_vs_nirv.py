#!/usr/bin/env python3
"""
One-off analysis: dead trees per hectare (masked merged map with confidence) vs Landsat
peak-summer NIRv (merged, clipped), on the shared 100 m EPSG:5070 grid.

extract  reads both maps in strips and keeps cells with n_trees >= --min_trees and a finite
         nirv_summer; writes <out_dir>/mortality_vs_nirv_ge<min>.csv.gz with columns
         x, y (cell centre, EPSG:5070), state, n_trees, n_trees_conf50, forest_frac,
         conf_mean, nirv_summer, savi_summer, nirv_matched, savi_matched,
         valid_frac_summer, year_mean
plot     density (hexbin, log count) of n_trees vs nirv_summer with the binned median and
         interquartile range; writes a PNG beside the table.
Heavy read: run through sbatch (analysis/mortality_vs_nirv.sbatch).
"""
import argparse
import os
import time

import numpy as np

M = "/scratch/rxv7nr/naip_pc/_merged"
MORT = os.path.join(M, "hectares_merged_md1_clipped_watermasked_conf.tif")
VI = os.path.join(M, "landsat_vi_merged_clipped.tif")
STATES = "/scratch/rxv7nr/naip_pc/_reference/state_boundaries/target_states_cb2025_5070.shp"
OUT = "/scratch/rxv7nr/naip_pc/_analysis"


def extract(min_trees, path, strip=1000):
    import geopandas as gpd
    import pandas as pd
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window

    t0 = time.time()
    g = gpd.read_file(STATES)
    codes = list(g["STUSPS"])
    parts = []
    with rasterio.open(MORT) as a, rasterio.open(VI) as b:
        assert a.transform == b.transform and a.shape == b.shape, "grids differ"
        ia = {n: i + 1 for i, n in enumerate(a.descriptions)}
        ib = {n: i + 1 for i, n in enumerate(b.descriptions)}
        ma = ["n_trees", "n_trees_conf50", "forest_frac", "conf_mean", "year_mean"]
        mb = ["nirv_summer", "savi_summer", "nirv_matched", "savi_matched", "valid_frac_summer"]
        for r0 in range(0, a.height, strip):
            h = min(strip, a.height - r0)
            w = Window(0, r0, a.width, h)
            n = a.read(ia["n_trees"], window=w)
            v = b.read(ib["nirv_summer"], window=w)
            keep = (n >= min_trees) & np.isfinite(v)
            if not keep.any():
                continue
            rr, cc = np.nonzero(keep)
            d = {k: a.read(ia[k], window=w)[keep] for k in ma}
            d.update({k: b.read(ib[k], window=w)[keep] for k in mb})
            st = rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)), out_shape=(h, a.width),
                           transform=a.window_transform(w), fill=0, dtype="uint8")[keep]
            x, y = a.transform * (cc + 0.5, rr + r0 + 0.5)
            d.update(x=x, y=y, state=np.array([""] + codes)[st])
            parts.append(pd.DataFrame(d))
            print(f"rows {r0 + h}/{a.height}: {sum(len(p) for p in parts):,} cells ({time.time() - t0:.0f}s)", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df[["x", "y", "state"] + ma[:4] + mb + ["year_mean"]]
    df.to_csv(path, index=False, float_format="%.7g")
    print(f"wrote {path}: {len(df):,} cells", flush=True)
    print(df.groupby("state").size().to_string(), flush=True)
    return df


def plot(df, min_trees, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from scipy.stats import spearmanr

    ink, muted, grid, surf = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
    ramp = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # sequential blue
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    x, y = df["n_trees"].to_numpy(), df["nirv_summer"].to_numpy()
    xmax = float(np.percentile(x, 99.5))
    rho = spearmanr(x, y).statistic

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=surf)
    ax.set_facecolor(surf)
    hb = ax.hexbin(x, y, gridsize=(70, 50), extent=(min_trees, xmax, np.percentile(y, 0.1), np.percentile(y, 99.9)),
                   cmap=cmap, norm=LogNorm(), mincnt=1, linewidths=0)
    edges = np.arange(min_trees, xmax + 10, 10)            # 10-tree bins
    mid, med, q1, q3 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = y[(x >= lo) & (x < hi)]
        if s.size >= 50:
            mid.append((lo + hi) / 2)
            q1.append(np.percentile(s, 25)); med.append(np.median(s)); q3.append(np.percentile(s, 75))
    import matplotlib.patheffects as pe
    halo = [pe.Stroke(linewidth=4.5, foreground=surf), pe.Normal()]
    ax.plot(mid, q1, color=ink, linewidth=1.3, linestyle=(0, (4, 3)), path_effects=halo, label="25th / 75th percentile")
    ax.plot(mid, q3, color=ink, linewidth=1.3, linestyle=(0, (4, 3)), path_effects=halo)
    ax.plot(mid, med, color=ink, linewidth=2.2, path_effects=halo, label="Median NIRv (10-tree bins)")
    ax.set_xlim(min_trees, xmax)
    ax.set_xlabel("Dead trees per hectare (n_trees)")
    ax.set_ylabel("Peak-summer NIRv (Landsat, Jul–Aug)")
    ax.set_title(f"Dead trees vs peak-summer NIRv, hectares with ≥ {min_trees} dead trees\n", loc="left", fontsize=12)
    ax.text(0, 1.015, f"{len(df):,} hectares · Spearman ρ = {rho:.2f} · x-axis cut at the 99.5th percentile "
            f"({xmax:.0f}); {np.mean(x > xmax):.1%} of hectares beyond", transform=ax.transAxes, color=muted, fontsize=8.5)
    ax.grid(color=grid, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Hectares per hexagon", color=ink); cb.outline.set_visible(False)
    leg = ax.legend(loc="upper right", frameon=True, facecolor=surf, edgecolor=grid, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(png, dpi=200, facecolor=surf)
    print(f"wrote {png}; Spearman rho {rho:.3f}; x cut {xmax:.0f}", flush=True)
    print("binned medians: " + ", ".join(f"{m:.0f}:{v:.3f}" for m, v in zip(mid, med)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min_trees", type=float, default=50)
    ap.add_argument("--out_dir", default=OUT)
    ap.add_argument("--replot", action="store_true", help="Plot from an existing table")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.join(a.out_dir, f"mortality_vs_nirv_ge{a.min_trees:g}")
    if a.replot and os.path.exists(stem + ".csv.gz"):
        import pandas as pd
        df = pd.read_csv(stem + ".csv.gz")
    else:
        df = extract(a.min_trees, stem + ".csv.gz")
    plot(df, int(a.min_trees), stem + ".png")


if __name__ == "__main__":
    main()
