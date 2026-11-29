#!/usr/bin/env python3
"""
Multi-state Landsat forest-loss comparison: combines the per-state extractions of
loss_compare_state.py (whatever states exist in _analysis/loss_compare/west/) into tables and figures.

Definitions (as in loss_compare.py, OR 2022)
  mortality hectare  n_trees >= 25 on the water- and 1985-forest-masked merged map
  flagged            product loss on >= 5% of the hectare in the window; missed = not flagged by
                     either Hansen GFC or LCMS any loss
  windows            per state, relative to its NAIP year Y: w10 = Y-10..Y (MAIN), w5 = Y-5..Y, all = ..Y
  greenness          nirv_summer and savi_summer (peak-summer Landsat)
  grouping schemes   "state": deciles / terciles computed within each state (the pooled "All states"
                     panel then pools each hectare's own-state group); "west": fixed cut-points from
                     the pooled mortality hectares of all states present

Outputs in _analysis/loss_compare/west/ (CSV for every figure; R: loss_compare_west.R):
  west_by_trees.csv                share flagged per dead-tree bin x product x window, per state and All
  west_deciles.csv                 share flagged by greenness decile x dead-tree bin x window x product x scheme
  west_terciles.csv                missed rate by greenness tercile x dead-tree bin x window x scheme, with cut-points
  west_terciles_landcover.csv      missed rate by tercile x dominant LCMS land cover (main window, >= 25 trees)
  west_terciles_conf50.csv         median conf>=0.5 share of missed vs flagged hectares per tercile (main window)
  west_by_trees.png, west_deciles_<index>_<scheme>.png, west_terciles_<index>_<scheme>.png, west_missed_map.png
--season may_aug: only hectares flown May 1 - Aug 31 (NAIP acq_doy 121-243; growing season, to exclude
leaf-off / senescent imagery); outputs in west/season_may_aug/ with the same names.
Run through sbatch (loss_compare_west.sbatch); light enough for all states (a few million rows).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ROOT = "/scratch/rxv7nr/naip_pc"
D = os.path.join(ROOT, "_analysis", "loss_compare", "west")
OUTD, SEASON_NOTE = D, ""
BOUND = os.path.join(ROOT, "_reference", "state_boundaries", "target_states_cb2025_5070.shp")
REF = os.path.join(ROOT, "_merged", "hectares_merged_md1_clipped_watermasked_forest1985.tif")
PRODUCTS = ["hansen", "lcms", "stress", "either"]
PNAME = {"hansen": "Hansen GFC loss", "lcms": "LCMS any loss", "stress": "LCMS insect/disease/drought",
         "either": "Either product"}
WINDOWS = ["w5", "w10", "all"]
WNAME = {"w5": "Y−5 to Y", "w10": "Y−10 to Y", "all": "any year to Y"}
MAIN = "w10"
INDICES = {"nirv_summer": "NIRv", "savi_summer": "SAVI"}
TB = [(25, 49), (50, 99), (100, np.inf)]
BINS = ["0", "1–4", "5–9", "10–24", "25–49", "50–99", "≥100"]
LC_NAMES = {1: "Trees", 2: "Shrubs & trees", 3: "Grass & trees", 4: "Barren & trees", 5: "Shrub / grass",
            6: "Barren", 7: "Water / snow", 0: "Mixed (< 50% one class)"}
TERC = ["Low", "Medium", "High"]
INK, MUTED, GRID, SURF = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
BLUES = ["#9ec5f0", "#2a78d6", "#0b3d7a"]
PCOL = {"hansen": "#2a78d6", "lcms": "#e07b28", "stress": "#1a9e77", "either": INK}


def lab(b):
    return f"≥{b[0]}" if not np.isfinite(b[1]) else f"{b[0]}–{b[1]}"


def load(season="all"):
    frames = []
    for f in sorted(glob.glob(os.path.join(D, "*_mortality.npz"))):
        z = np.load(f)
        df = pd.DataFrame({k: z[k] for k in z.files if k not in ("state", "year")})
        df.insert(0, "state", str(z["state"]))
        df.insert(1, "year", int(z["year"]))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if season == "may_aug":
        if "acq_doy" not in df:
            raise SystemExit("acq_doy missing in the per-state tables: rerun loss_compare_state.py")
        df = df[(df.acq_doy >= 121) & (df.acq_doy <= 243)].reset_index(drop=True)
    bits = df["flags"].to_numpy().astype(np.uint16)
    for i, p in enumerate(PRODUCTS):
        for j, w in enumerate(WINDOWS):
            df[f"f_{p}_{w}"] = ((bits >> (i * 3 + j)) & 1).astype(bool)
    df["tb"] = pd.cut(df.n_trees, [24.5, 49.5, 99.5, np.inf], labels=[lab(b) for b in TB])
    return df


def groups(df, idx, k):
    """Quantile group (0..k-1) per hectare: per-state ('state') and pooled ('west'); edges per state."""
    out, edges = {}, {}
    ok = np.isfinite(df[idx])
    qs = np.linspace(0, 100, k + 1)
    g = np.full(len(df), -1)
    for st, ix in df[ok].groupby("state").groups.items():
        e = np.nanpercentile(df.loc[ix, idx], qs)
        g[df.index.get_indexer(ix)] = np.clip(np.searchsorted(e, df.loc[ix, idx], side="right") - 1, 0, k - 1)
        edges[("state", st)] = e
    out["state"] = g
    e = np.nanpercentile(df.loc[ok, idx], qs)
    gw = np.full(len(df), -1)
    gw[ok.to_numpy()] = np.clip(np.searchsorted(e, df.loc[ok, idx], side="right") - 1, 0, k - 1)
    out["west"] = gw
    edges[("west", "All")] = e
    return out, edges


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", choices=["all", "may_aug"], default="all")
    a = ap.parse_args()
    global OUTD, SEASON_NOTE
    OUTD = D if a.season == "all" else os.path.join(D, "season_may_aug")
    SEASON_NOTE = "" if a.season == "all" else "; only hectares flown May 1–Aug 31"
    os.makedirs(OUTD, exist_ok=True)
    df = load(a.season)
    states = sorted(df.state.unique())
    panels = states + (["All states"] if len(states) > 1 else [])
    sel = lambda s: df if s == "All states" else df[df.state == s]
    print(f"states: {', '.join(f'{s} {df[df.state == s].year.iloc[0]}' for s in states)}; mortality hectares {len(df):,}",
          flush=True)

    # by-trees: per state and pooled
    bt = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(D, "*_by_trees.csv")))
                    if not os.path.basename(f).startswith("west_")])
    if "season" in bt:
        bt = bt[bt.season == a.season].drop(columns="season")
    elif a.season != "all":
        raise SystemExit("season column missing in the per-state by_trees tables: rerun loss_compare_state.py")
    allb = bt.groupby(["trees", "product", "window"], sort=False)[["hectares", "flagged"]].sum().reset_index()
    allb.insert(0, "state", "All states"); allb.insert(1, "year", -1)
    bt = pd.concat([bt, allb], ignore_index=True)
    bt["share_flagged"] = bt.flagged / bt.hectares.where(bt.hectares > 0)
    bt.to_csv(os.path.join(OUTD, "west_by_trees.csv"), index=False, float_format="%.5g")

    dec_rows, ter_rows, lc_rows, cf_rows = [], [], [], []
    for idx, iname in INDICES.items():
        dg, _ = groups(df, idx, 10)
        tg, tedges = groups(df, idx, 3)
        for scheme in ("state", "west"):
            for s in panels:
                sub = sel(s)
                ii = sub.index.to_numpy()
                d, t = dg[scheme][ii], tg[scheme][ii]
                for tb in [lab(b) for b in TB]:
                    mtb = (sub.tb == tb).to_numpy()
                    for k in range(10):
                        m = mtb & (d == k)
                        if not m.any():
                            continue
                        med = float(np.nanmedian(sub[idx].to_numpy()[m]))
                        for w in WINDOWS:
                            for p in PRODUCTS:
                                dec_rows.append(dict(state=s, index=iname, scheme=scheme, window=w, product=p, trees=tb,
                                                     decile=k + 1, index_median=med, hectares=int(m.sum()),
                                                     share_flagged=float(sub[f"f_{p}_{w}"].to_numpy()[m].mean())))
                e = tedges.get((scheme, s)) if scheme == "state" else tedges[("west", "All")]
                for tb in ["all ≥ 25"] + [lab(b) for b in TB]:
                    mtb = np.ones(len(sub), bool) if tb.startswith("all") else (sub.tb == tb).to_numpy()
                    for k in range(3):
                        m = mtb & (t == k)
                        for w in WINDOWS:
                            ter_rows.append(dict(state=s, index=iname, scheme=scheme, window=w, trees=tb, tercile=TERC[k],
                                                 cut_low_med=e[1] if e is not None else np.nan,
                                                 cut_med_high=e[2] if e is not None else np.nan, hectares=int(m.sum()),
                                                 missed=float((~sub[f"f_either_{w}"].to_numpy()[m]).mean()) if m.any() else np.nan))
                for k in range(3):
                    mk = t == k
                    miss = ~sub[f"f_either_{MAIN}"].to_numpy()
                    for code, nm in LC_NAMES.items():
                        m = mk & (sub.lc.to_numpy() == code)
                        if m.any():
                            lc_rows.append(dict(state=s, index=iname, scheme=scheme, tercile=TERC[k], landcover=nm,
                                                hectares=int(m.sum()), missed=float(miss[m].mean())))
                    c = sub.conf50_share.to_numpy()
                    cf_rows.append(dict(state=s, index=iname, scheme=scheme, tercile=TERC[k], hectares=int(mk.sum()),
                                        missed=float(miss[mk].mean()) if mk.any() else np.nan,
                                        conf50_missed=float(np.nanmedian(c[mk & miss])) if (mk & miss).any() else np.nan,
                                        conf50_flagged=float(np.nanmedian(c[mk & ~miss])) if (mk & ~miss).any() else np.nan))
    dec, ter = pd.DataFrame(dec_rows), pd.DataFrame(ter_rows)
    lcd, cf = pd.DataFrame(lc_rows), pd.DataFrame(cf_rows)
    dec.to_csv(os.path.join(OUTD, "west_deciles.csv"), index=False, float_format="%.5g")
    ter.to_csv(os.path.join(OUTD, "west_terciles.csv"), index=False, float_format="%.5g")
    lcd.to_csv(os.path.join(OUTD, "west_terciles_landcover.csv"), index=False, float_format="%.5g")
    cf.to_csv(os.path.join(OUTD, "west_terciles_conf50.csv"), index=False, float_format="%.5g")

    pd.set_option("display.width", 250)
    print(f"\nshare flagged by either product ({WNAME[MAIN]}), by dead trees per hectare:")
    print(bt[(bt["product"] == "either") & (bt.window == MAIN)].pivot_table(index="state", columns="trees",
          values="share_flagged", sort=False)[BINS].round(3).to_string())
    for iname in INDICES.values():
        for scheme in ("state", "west"):
            q = ter[(ter["index"] == iname) & (ter.scheme == scheme) & (ter.window == MAIN)]
            print(f"\nmissed rate ({WNAME[MAIN]}) by {iname} tercile, {scheme} cut-points:")
            print(q.pivot_table(index=["state", "trees"], columns="tercile", values="missed", sort=False)[TERC]
                  .round(3).to_string())
    print("\nconf>=0.5 share, missed vs flagged (NIRv, state terciles):")
    print(cf[(cf["index"] == "NIRv") & (cf.scheme == "state")].round(3).to_string(index=False), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK})
    plot_by_trees(bt, panels, plt)
    for iname in INDICES.values():
        for scheme in ("state", "west"):
            plot_deciles(dec, panels, iname, scheme, plt)
            plot_terciles(ter, panels, iname, scheme, plt)
    plot_map(df, plt)


def grid(n, plt, w=3.4, h=3.0):
    nc = min(n, 4)
    nr = -(-n // nc)
    fig, axs = plt.subplots(nr, nc, figsize=(max(w * nc, 11), h * nr + 0.9), sharey=True, squeeze=False, facecolor=SURF)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    return fig, axs.flat


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def finish(fig, title, sub, name, plt):
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 1 - 0.55 / fig.get_figheight(), sub + SEASON_NOTE, color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.8 / fig.get_figheight()))
    fig.savefig(os.path.join(OUTD, name), dpi=180, facecolor=SURF)
    plt.close(fig)
    print("wrote", os.path.join(OUTD, name), flush=True)


def ptitle(ax, s, df_year=None):
    ax.set_title(s, loc="left", fontsize=10.5, fontweight="bold")


def plot_by_trees(bt, panels, plt):
    fig, axs = grid(len(panels), plt)
    for ax, s in zip(axs, panels):
        for p in PRODUCTS:
            q = bt[(bt.state == s) & (bt["product"] == p) & (bt.window == MAIN)].set_index("trees").reindex(BINS)
            ax.plot(range(len(BINS)), q.share_flagged * 100, color=PCOL[p], lw=2.4 if p == "either" else 1.6,
                    marker="o", ms=4.5, mec=SURF, mew=1.1, label=PNAME[p])
        style(ax)
        ax.set_xticks(range(len(BINS))); ax.set_xticklabels(BINS, fontsize=7.5)
        ax.set_ylim(0, 102)
        yr = bt[bt.state == s].year.iloc[0]
        ptitle(ax, s + (f" {yr}" if yr > 0 else ""))
    axs[0].set_ylabel("Hectares flagged (%)")
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    finish(fig, f"Share of hectares where Landsat loss products map loss, by NAIP dead-tree count (loss {WNAME[MAIN]})",
           "Flagged = loss on ≥ 5% of the hectare; Y = the state's NAIP year; x = dead trees per hectare; water- and "
           "1985-forest-masked merged map", "west_by_trees.png", plt)


def plot_deciles(dec, panels, iname, scheme, plt):
    fig, axs = grid(len(panels), plt)
    for ax, s in zip(axs, panels):
        q = dec[(dec.state == s) & (dec["index"] == iname) & (dec.scheme == scheme) & (dec.window == MAIN)
                & (dec["product"] == "either")]
        for (t, g), c in zip(q.groupby("trees", sort=False), BLUES):
            ax.plot(g.index_median, g.share_flagged * 100, color=c, lw=1.9, marker="o", ms=4, mec=SURF, mew=1,
                    label=f"{t} dead trees/ha")
        style(ax)
        ax.set_ylim(0, 102)
        ptitle(ax, s)
        ax.set_xlabel(f"Peak-summer {iname} (decile medians)", fontsize=8.5)
    axs[0].set_ylabel("Flagged by Hansen or LCMS (%)")
    axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    sch = "deciles within each state" if scheme == "state" else "fixed deciles of all states pooled"
    finish(fig, f"Mortality hectares flagged by a loss product by {iname} (loss {WNAME[MAIN]})",
           f"Hectares with ≥ 25 NAIP dead trees; {iname} {sch}; flagged = Hansen GFC or LCMS loss on ≥ 5% of the hectare",
           f"west_deciles_{iname.lower()}_{scheme}.png", plt)


def plot_terciles(ter, panels, iname, scheme, plt):
    fig, axs = grid(len(panels), plt)
    xs, w = np.arange(3), 0.26
    for ax, s in zip(axs, panels):
        q = ter[(ter.state == s) & (ter["index"] == iname) & (ter.scheme == scheme) & (ter.window == MAIN)]
        for i, (t, c) in enumerate(zip([lab(b) for b in TB], BLUES)):
            g = q[q.trees == t].set_index("tercile").reindex(TERC)
            ax.bar(xs + (i - 1) * w, g.missed * 100, width=w - 0.03, color=c, label=f"{t} dead trees/ha")
        style(ax); ax.grid(axis="x", visible=False)
        g0 = q[q.trees == lab(TB[0])].set_index("tercile").reindex(TERC)
        c1, c2 = g0.cut_low_med.iloc[0], g0.cut_med_high.iloc[0]
        tl = ([f"Low\n≤{c1:.3f}", f"Med\n{c1:.3f}–{c2:.3f}", f"High\n>{c2:.3f}"] if np.isfinite(c1) else TERC)
        ax.set_xticks(xs); ax.set_xticklabels(tl, fontsize=7.5)
        ptitle(ax, s)
    axs[0].set_ylabel("Missed by both products (%)")
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    sch = "terciles within each state" if scheme == "state" else "fixed terciles of all states pooled"
    finish(fig, f"Mortality missed by both loss products by {iname} tercile (loss {WNAME[MAIN]})",
           f"Hectares with ≥ 25 NAIP dead trees; {iname} {sch}; missed = no Hansen GFC or LCMS loss on ≥ 5% of the hectare",
           f"west_terciles_{iname.lower()}_{scheme}.png", plt)


def plot_map(df, plt):
    import geopandas as gpd
    import rasterio
    from matplotlib.colors import LinearSegmentedColormap
    r = rasterio.open(REF)
    K = 10
    H, W = -(-r.height // K), -(-r.width // K)
    miss = ~df[f"f_either_{MAIN}"].to_numpy()
    rr, cc = df.row.to_numpy() // K, df.col.to_numpy() // K
    tot = np.zeros((H, W)); mis = np.zeros((H, W))
    np.add.at(tot, (rr, cc), 1); np.add.at(mis, (rr, cc), miss)
    share = np.where(tot >= 5, mis / np.maximum(tot, 1) * 100, np.nan)
    ext = (r.transform.c, r.transform.c + W * K * 100, r.transform.f - H * K * 100, r.transform.f)
    b = gpd.read_file(BOUND)
    cmap = LinearSegmentedColormap.from_list("b", ["#dbe9f8", "#2a78d6", "#0b2f5e"])
    fig, axs = plt.subplots(1, 2, figsize=(15, 8.5), facecolor=SURF)
    for ax, arr, ttl, lbl in ((axs[0], np.where(mis > 0, mis, np.nan), "Missed mortality hectares per km²",
                               "hectares per km²"),
                              (axs[1], share, "Share of mortality hectares missed (km² cells with ≥ 5)", "%")):
        ax.set_facecolor(SURF)
        ax.imshow(np.where(tot > 0, 0, np.nan), extent=ext, cmap=LinearSegmentedColormap.from_list("g", [GRID, GRID]),
                  interpolation="nearest")
        im = ax.imshow(arr, extent=ext, cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
        b.boundary.plot(ax=ax, color=MUTED, lw=0.5)
        ax.set_xticks([]); ax.set_yticks([])
        [sp.set_visible(False) for sp in ax.spines.values()]
        ax.set_title(ttl, loc="left", fontsize=10.5, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01); cb.set_label(lbl, color=MUTED); cb.outline.set_visible(False)
    fig.suptitle(f"NAIP mortality (≥ 25 dead trees/ha) not mapped as loss by Hansen GFC or LCMS, loss {WNAME[MAIN]}",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.935, "Grey = 1 km cells with mortality hectares but none missed; states processed: "
             + ", ".join(sorted(df.state.unique())) + SEASON_NOTE, color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUTD, "west_missed_map.png"), dpi=170, facecolor=SURF)
    plt.close(fig)
    print("wrote", os.path.join(OUTD, "west_missed_map.png"), flush=True)


if __name__ == "__main__":
    main()
