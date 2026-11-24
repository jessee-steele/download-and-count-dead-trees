#!/usr/bin/env python3
"""
One-off analysis: dead trees per hectare (masked merged map with confidence) vs Landsat
peak-summer NIRv (merged, clipped), on the shared 100 m EPSG:5070 grid.

extract  reads both maps in strips and keeps cells with n_trees >= --min_trees and a finite
         nirv_summer; writes <out_dir>/mortality_vs_nirv_ge<min>.csv.gz with columns
         x, y (cell centre, EPSG:5070), state, n_trees, n_trees_conf50, forest_frac,
         conf_mean, nirv_summer, savi_summer, nirv_matched, savi_matched,
         valid_frac_summer, year_mean
plot     density (hexbin, log count) of n_trees vs nirv_summer over the full range (no axis
         cut) with the binned median and interquartile range: <stem>.png (all states) and
         <stem>_by_state.png (one panel per state, shared axes and colour scale).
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


INK, MUTED, GRID, SURF = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # sequential blue


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    return plt


def _panel(ax, x, y, extent, gridsize, min_trees, lw=1.0):
    """Hexbin density (full range, no cut) + binned median and quartiles; returns (hexbin, mids, medians)."""
    import matplotlib.patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    ax.set_facecolor(SURF)
    hb = ax.hexbin(x, y, gridsize=gridsize, extent=extent, cmap=LinearSegmentedColormap.from_list("blue", RAMP),
                   norm=LogNorm(), mincnt=1, linewidths=0)
    edges = np.arange(min_trees, x.max() + 10, 10)          # 10-tree bins; line only where a bin has >= 50 ha
    idx = np.digitize(x, edges) - 1
    order = np.argsort(idx, kind="stable")
    bounds = np.searchsorted(idx[order], np.arange(len(edges)))
    mid, med, q1, q3 = [], [], [], []
    for i in range(len(edges) - 1):
        s = y[order[bounds[i]:bounds[i + 1]]]
        if s.size >= 50:
            mid.append(edges[i] + 5)
            a, b, c = np.percentile(s, [25, 50, 75])
            q1.append(a); med.append(b); q3.append(c)
    halo = [pe.Stroke(linewidth=4.5 * lw, foreground=SURF), pe.Normal()]
    ax.plot(mid, q1, color=INK, linewidth=1.3 * lw, linestyle=(0, (4, 3)), path_effects=halo, label="25th / 75th percentile")
    ax.plot(mid, q3, color=INK, linewidth=1.3 * lw, linestyle=(0, (4, 3)), path_effects=halo)
    ax.plot(mid, med, color=INK, linewidth=2.2 * lw, path_effects=halo, label="Median NIRv (10-tree bins, >= 50 ha)")
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return hb, mid, med


def plot(df, min_trees, png):
    from scipy.stats import spearmanr
    plt = _setup()
    x, y = df["n_trees"].to_numpy(), df["nirv_summer"].to_numpy()
    rho = spearmanr(x, y).statistic
    pad = 0.01 * (y.max() - y.min())
    ext = (min_trees, x.max(), y.min() - pad, y.max() + pad)
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=SURF)
    hb, mid, med = _panel(ax, x, y, ext, (90, 50), min_trees)
    ax.set_xlabel("Dead trees per hectare (n_trees)")
    ax.set_ylabel("Peak-summer NIRv (Landsat, Jul–Aug)")
    ax.set_title(f"Dead trees vs peak-summer NIRv, hectares with ≥ {min_trees} dead trees\n", loc="left", fontsize=12)
    ax.text(0, 1.015, f"{len(df):,} hectares · Spearman ρ = {rho:.2f} · full range: n_trees up to {x.max():.0f}, "
            f"NIRv {y.min():.3f} to {y.max():.3f}", transform=ax.transAxes, color=MUTED, fontsize=8.5)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Hectares per hexagon", color=INK); cb.outline.set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor=SURF, edgecolor=GRID, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(png, dpi=200, facecolor=SURF)
    print(f"wrote {png}; Spearman rho {rho:.3f}; n_trees max {x.max():.0f}; "
          f"percentiles 99/99.9: {np.percentile(x, [99, 99.9]).round(0)}", flush=True)
    print("binned medians: " + ", ".join(f"{m:.0f}:{v:.3f}" for m, v in zip(mid, med)), flush=True)


def plot_states(df, min_trees, png):
    """Small multiples: one panel per state, shared axes (full range) and one shared colour scale."""
    from scipy.stats import spearmanr
    plt = _setup()
    x, y = df["n_trees"].to_numpy(), df["nirv_summer"].to_numpy()
    pad = 0.01 * (y.max() - y.min())
    ext = (min_trees, x.max(), y.min() - pad, y.max() + pad)
    states = sorted(s for s in df["state"].dropna().unique() if s)
    ncol = 4
    nrow = int(np.ceil(len(states) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow + 0.9), sharex=True, sharey=True, facecolor=SURF)
    axs = axs.ravel()
    hbs, lines = [], []
    for ax, st in zip(axs, states):
        d = df[df["state"] == st]
        sx, sy = d["n_trees"].to_numpy(), d["nirv_summer"].to_numpy()
        hb, mid, med = _panel(ax, sx, sy, ext, (60, 30), min_trees, lw=0.8)
        hbs.append(hb)
        r = spearmanr(sx, sy).statistic
        ax.set_title(st, loc="left", fontsize=11, fontweight="bold")
        ax.text(1, 1.02, f"{len(d):,} ha · ρ = {r:.2f} · max {sx.max():.0f}", transform=ax.transAxes,
                ha="right", color=MUTED, fontsize=8)
        lines.append(f"{st}: n {len(d):,}, rho {r:.3f}, n_trees median {np.median(sx):.0f} max {sx.max():.0f}, "
                     f"NIRv median {np.median(sy):.3f}; binned median at first/last bin "
                     f"{med[0]:.3f}/{med[-1]:.3f} (x {mid[0]:.0f}/{mid[-1]:.0f})" if med else f"{st}: n {len(d)}")
    for ax in axs[len(states):]:
        ax.set_visible(False)
    vmax = max(h.get_array().max() for h in hbs)
    for h in hbs:
        h.set_clim(1, vmax)
    for ax in axs[::ncol]:
        ax.set_ylabel("Peak-summer NIRv")
    for i, ax in enumerate(axs[:len(states)]):
        if i + ncol >= len(states):
            ax.set_xlabel("Dead trees per hectare")
            ax.xaxis.set_tick_params(labelbottom=True)
    n_out = int((df["state"].fillna("") == "").sum())
    fig.suptitle(f"Dead trees vs peak-summer NIRv by state, hectares with ≥ {min_trees} dead trees", x=0.01, ha="left",
                 fontsize=13)
    fig.text(0.01, 0.955 if nrow <= 3 else 0.965, f"Shared axes, full range (no cut) · solid: median NIRv, dashed: 25th/75th "
             f"percentile, 10-tree bins with ≥ 50 ha · {n_out} ha on state lines not assigned to a state",
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.93, 0.94))
    cax = fig.add_axes((0.94, 0.25, 0.012, 0.5))
    cb = fig.colorbar(hbs[0], cax=cax)
    cb.set_label("Hectares per hexagon", color=INK); cb.outline.set_visible(False)
    fig.savefig(png, dpi=170, facecolor=SURF)
    print(f"wrote {png}", flush=True)
    print("\n".join(lines), flush=True)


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
    plot_states(df, int(a.min_trees), stem + "_by_state.png")


if __name__ == "__main__":
    main()
