#!/usr/bin/env python3
"""
One-off analysis: where does the NAIP dead-tree map see mortality that Landsat forest loss
products (Hansen GFC v1.13, USFS LCMS v2025-11) do not? Compared per hectare for one state-year
(default OR 2022) on the 100 m EPSG:5070 grid.

Inputs (all on the same hectare grid)
  <ST_YEAR>/hectares/hectares_<ST>_<YEAR><--map_suffix>.tif   n_trees, covered_frac, forest_frac
      (default _watermasked; _watermasked_forest1985 = also masked to hectares >= 50% NLCD 1985 forest)
  <ST_YEAR>/landsat_vi/landsat_vi_<ST>_<YEAR>.tif           nirv_summer (peak-summer NIRv)
  _analysis/loss_compare/loss_products_<ST>_<YEAR>.tif      loss_products_fetch.py
  _analysis/loss_compare/loss_products_<ST>_<YEAR>_lc.tif   loss_products_fetch.py --landcover_only

A hectare is "flagged" by a product when the product's loss covers >= --flag_frac (0.05) of it
in the window (w5 = Y-5..Y, w10 = Y-10..Y, all = product start..Y); "either" = Hansen loss or
LCMS loss (any vegetation-loss cause). "Mortality" = n_trees >= --min_trees (25); a mortality
hectare is "missed" when neither product flags it in the w5 window. Only fully imaged
hectares (covered_frac >= 0.99) are used.

Outputs in _analysis/loss_compare/:
  loss_compare_<ST>_<YEAR>_by_trees.csv     share flagged per dead-tree bin, product and window
  loss_compare_<ST>_<YEAR>_missed_vs_flagged.csv   medians/shares of covariates
  loss_compare_<ST>_<YEAR>_by_nirv.csv      share flagged by NIRv decile x dead-tree bin (w5)
  loss_compare_<ST>_<YEAR>_by_nirv_windows.csv   same for every product and window (+ _by_nirv_windows.png)
  loss_compare_<ST>_<YEAR>_low_nirv_windows.csv   missed rate by NIRv tercile x dead-tree bin for each window
  loss_compare_<ST>_<YEAR>_low_nirv.csv     low-NIRv test: missed rate by NIRv tercile x dead-tree bin and
                                            x dominant LCMS land cover, with the high-confidence share
                                            (n_trees_conf50 / n_trees) of missed vs flagged hectares
  loss_compare_<ST>_<YEAR>_agreement.tif    per hectare: 0 < min_trees, 1 mortality flagged, 2 missed (w5)
  loss_compare_<ST>_<YEAR>_by_trees.png, _by_nirv.png, _low_nirv.png, _map.png

Two NIRv tests on mortality hectares, both within dead-tree bins so density is held constant:
  green understory: is mortality missed more often at HIGH summer NIRv (live understory / remaining
    canopy keeps the Landsat signal green)?
  barren / sparse: is it missed more often at LOW NIRv (little vegetation signal to lose)?
  Low-NIRv misses can also be NAIP false positives (rocks, shadows, shrubs); the conf50 share
  compares detection confidence of missed and flagged hectares in each NIRv tercile.
Run through sbatch (loss_compare.sbatch).
"""
import argparse
import os

import numpy as np

ROOT = "/scratch/rxv7nr/naip_pc"
OUT = os.path.join(ROOT, "_analysis", "loss_compare")
BOUND = os.path.join(ROOT, "_reference", "state_boundaries", "target_states_cb2025_5070.shp")
BINS = [(0, 0), (1, 4), (5, 9), (10, 24), (25, 49), (50, 99), (100, np.inf)]
LC_ORDER = ["Trees", "Shrubs & trees", "Grass & trees", "Barren & trees", "Shrub / grass", "Barren", "Water / snow",
            "Mixed (< 50% one class)"]
INK, MUTED, GRID, SURF = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
PROD = {"Hansen GFC loss": ("#2a78d6", "hansen_loss"), "LCMS any loss": ("#e07b28", "lcms_loss"),
        "LCMS insect/disease/drought": ("#1a9e77", "lcms_stress"), "Either product": (INK, "either")}


def lab(b):
    lo, hi = b
    return "0" if hi == 0 else (f"≥{lo}" if not np.isfinite(hi) else f"{lo}–{hi}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="OR")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--flag_frac", type=float, default=0.05)
    ap.add_argument("--min_trees", type=float, default=25)
    ap.add_argument("--map_suffix", default="_watermasked",
                    help="Hectare map hectares_<ST>_<YEAR><suffix>.tif, e.g. _watermasked_forest1985 (1985-forest mask); "
                         "outputs are named loss_compare_<ST>_<YEAR><suffix without _watermasked>_*")
    a = ap.parse_args()
    import pandas as pd
    import rasterio
    st, y = a.state, a.year
    tag = f"{st}_{y}"
    h = rasterio.open(os.path.join(ROOT, tag, "hectares", f"hectares_{tag}{a.map_suffix}.tif"))
    otag = tag + a.map_suffix.replace("_watermasked", "")     # output name, e.g. OR_2022_forest1985
    lv = rasterio.open(os.path.join(ROOT, tag, "landsat_vi", f"landsat_vi_{tag}.tif"))
    lp = rasterio.open(os.path.join(OUT, f"loss_products_{tag}.tif"))
    assert h.transform == lv.transform == lp.transform and h.shape == lv.shape == lp.shape
    rd = lambda s, b: s.read(list(s.descriptions).index(b) + 1)
    n = rd(h, "n_trees")
    use = np.isfinite(n) & (rd(h, "covered_frac") >= 0.99) & np.isfinite(rd(lp, "lcms_loss_w5"))
    R, C = np.nonzero(use)
    n = n[use]
    v = {"n_trees": n, "forest_frac": rd(h, "forest_frac")[use], "nirv_summer": rd(lv, "nirv_summer")[use]}
    with np.errstate(invalid="ignore", divide="ignore"):
        v["conf50_share"] = np.where(n > 0, rd(h, "n_trees_conf50")[use] / n, np.nan)
    for b in lp.descriptions:
        v[b] = rd(lp, b)[use]
    lcf = rasterio.open(os.path.join(OUT, f"loss_products_{tag}_lc.tif"))
    assert lcf.transform == h.transform
    lcn = list(lcf.descriptions)
    lcs = np.stack([lcf.read(i + 1)[use] for i in range(len(lcn))])
    LCNAME = {"lc_trees": "Trees", "lc_shrub_trees": "Shrubs & trees", "lc_grass_trees": "Grass & trees",
              "lc_barren_trees": "Barren & trees", "lc_shrub_grass": "Shrub / grass", "lc_barren": "Barren",
              "lc_other": "Water / snow"}
    dom = np.nanargmax(np.nan_to_num(lcs, nan=-1), axis=0)
    lcd = np.array([LCNAME[k] for k in lcn], dtype=object)[dom]
    lcd[np.nanmax(np.nan_to_num(lcs, nan=-1), axis=0) < 0.5] = "Mixed (< 50% one class)"
    fl = {}
    for w in ("w5", "w10", "all"):
        for nm, (_, key) in PROD.items():
            fl[(nm, w)] = ((v[f"hansen_loss_{w}"] >= a.flag_frac) | (v[f"lcms_loss_{w}"] >= a.flag_frac)) if key == "either" \
                else (v[f"{key}_{w}"] >= a.flag_frac)
    print(f"{tag}: {use.sum():,} fully imaged hectares; flag = product loss on >= {a.flag_frac:g} of the hectare", flush=True)

    # 1. share flagged per dead-tree bin
    rows = []
    for b in BINS:
        m = (n >= b[0]) & (n <= b[1])
        for (nm, w), f in fl.items():
            rows.append(dict(trees=lab(b), product=nm, window=w, hectares=int(m.sum()), share_flagged=f[m].mean()))
    bt = pd.DataFrame(rows)
    bt.to_csv(os.path.join(OUT, f"loss_compare_{otag}_by_trees.csv"), index=False, float_format="%.5g")
    pd.set_option("display.width", 220)
    print("\nshare of hectares flagged, by dead trees per hectare:")
    print(bt.pivot_table(index=["window", "product"], columns="trees", values="share_flagged", sort=False)
          [[lab(b) for b in BINS]].round(3).to_string(), flush=True)
    print("hectares per bin: " + ", ".join(f"{lab(b)} {int(((n >= b[0]) & (n <= b[1])).sum()):,}" for b in BINS))

    # 2. missed vs flagged mortality hectares (w5, either product)
    mort = n >= a.min_trees
    missed = mort & ~fl[("Either product", "w5")]
    print(f"\nmortality hectares (n_trees >= {a.min_trees:g}): {int(mort.sum()):,}; missed by both products (w5): "
          f"{int(missed.sum()):,} ({missed.sum() / mort.sum():.1%}); also missed with w10: "
          f"{int((mort & ~fl[('Either product', 'w10')]).sum()):,}; with all years: {int((mort & ~fl[('Either product', 'all')]).sum()):,}",
          flush=True)
    cov = ["n_trees", "nirv_summer", "hansen_treecover2000", "forest_frac", "lcms_lc_trees", "lcms_lc_treemix",
           "lcms_slowprob_max_w5", "lcms_fastprob_max_w5", "conf50_share"]
    mv = []
    for nm, m in (("missed", missed), ("flagged", mort & ~missed), ("no mortality (< min)", ~mort)):
        rec = dict(group=nm, hectares=int(m.sum()))
        for c in cov:
            rec[f"{c}_median"] = float(np.nanmedian(v[c][m]))
        for c in LC_ORDER:
            rec[f"lc_{c}"] = float(np.mean(lcd[m] == c))
        mv.append(rec)
    mv = pd.DataFrame(mv)
    mv.to_csv(os.path.join(OUT, f"loss_compare_{otag}_missed_vs_flagged.csv"), index=False, float_format="%.5g")
    print(mv.round(3).T.to_string(), flush=True)
    print("\nshare missed among mortality hectares by LCMS land cover in", y)
    for c in LC_ORDER:
        m = mort & (lcd == c)
        print(f"  {c:<30} {int(m.sum()):>9,} ha  missed {missed[m].mean() if m.any() else np.nan:.1%}", flush=True)

    # 3. share flagged vs NIRv deciles (green-understory test), within dead-tree bins
    dec = np.nanpercentile(v["nirv_summer"][mort], np.arange(0, 101, 10))
    q = np.clip(np.searchsorted(dec, v["nirv_summer"], side="right") - 1, 0, 9)
    rows = []
    tb = [(25, 49), (50, 99), (100, np.inf)]
    for b in tb:
        mb = (n >= b[0]) & (n <= b[1]) & np.isfinite(v["nirv_summer"])
        for k in range(10):
            m = mb & (q == k)
            rows.append(dict(trees=lab(b), nirv_decile=k + 1, nirv_lo=dec[k], nirv_hi=dec[k + 1], hectares=int(m.sum()),
                             nirv_median=float(np.nanmedian(v["nirv_summer"][m])) if m.any() else np.nan,
                             **{f"flag_{PROD[p][1]}": float(fl[(p, "w5")][m].mean()) if m.any() else np.nan for p in PROD},
                             treemix_share=float(np.mean(np.isin(lcd[m], ["Shrubs & trees", "Grass & trees"]))) if m.any() else np.nan,
                             barren_share=float(np.mean(np.isin(lcd[m], ["Barren & trees", "Barren"]))) if m.any() else np.nan,
                             conf50_median=float(np.nanmedian(v["conf50_share"][m])) if m.any() else np.nan,
                             treecover2000_median=float(np.nanmedian(v["hansen_treecover2000"][m])) if m.any() else np.nan))
    bn = pd.DataFrame(rows)
    bn.to_csv(os.path.join(OUT, f"loss_compare_{otag}_by_nirv.csv"), index=False, float_format="%.5g")
    # same, for every product and loss window (earlier loss counts too)
    rows = []
    for b in tb:
        mb = (n >= b[0]) & (n <= b[1]) & np.isfinite(v["nirv_summer"])
        for k in range(10):
            m = mb & (q == k)
            for (p, w), f in fl.items():
                rows.append(dict(trees=lab(b), nirv_decile=k + 1, nirv_median=float(np.nanmedian(v["nirv_summer"][m])),
                                 product=p, window=w, hectares=int(m.sum()), share_flagged=float(f[m].mean())))
    bnw = pd.DataFrame(rows)
    bnw.to_csv(os.path.join(OUT, f"loss_compare_{otag}_by_nirv_windows.csv"), index=False, float_format="%.5g")
    print("\nshare flagged by either product, by NIRv decile, per window:")
    print(bnw[bnw["product"] == "Either product"].pivot_table(index=["window", "trees"], columns="nirv_decile",
          values="share_flagged", sort=False).round(3).to_string(), flush=True)
    print("\nshare flagged by either product (w5), by summer-NIRv decile of mortality hectares:")
    print(bn.pivot_table(index="trees", columns="nirv_decile", values="flag_either", sort=False).round(3).to_string())
    print("NIRv decile edges: " + ", ".join(f"{x:.3f}" for x in dec), flush=True)

    # 3b. low-NIRv (barren / sparse) test: NIRv terciles of the mortality hectares
    t3 = np.nanpercentile(v["nirv_summer"][mort], [100 / 3, 200 / 3])
    terc = np.where(~np.isfinite(v["nirv_summer"]), "", np.where(v["nirv_summer"] <= t3[0], "Low NIRv",
                    np.where(v["nirv_summer"] <= t3[1], "Medium NIRv", "High NIRv")))
    rows = []
    for tl in ("Low NIRv", "Medium NIRv", "High NIRv"):
        for b in [(a.min_trees, np.inf)] + tb:
            mb = (n >= b[0]) & (n <= b[1]) & (terc == tl)
            for c in ["All"] + LC_ORDER:
                m = mb if c == "All" else mb & (lcd == c)
                if not m.any():
                    continue
                rows.append(dict(nirv_tercile=tl, nirv_lo=t3[0] if tl != "Low NIRv" else np.nan,
                                 nirv_hi=t3[1] if tl == "Medium NIRv" else (t3[0] if tl == "Low NIRv" else np.nan),
                                 trees="all ≥ %g" % a.min_trees if b == (a.min_trees, np.inf) else lab(b), landcover=c,
                                 hectares=int(m.sum()), missed=float(missed[m].mean()),
                                 missed_hansen=float((~fl[("Hansen GFC loss", "w5")])[m].mean()),
                                 missed_lcms=float((~fl[("LCMS any loss", "w5")])[m].mean()),
                                 conf50_missed=float(np.nanmedian(v["conf50_share"][m & missed])) if (m & missed).any() else np.nan,
                                 conf50_flagged=float(np.nanmedian(v["conf50_share"][m & ~missed])) if (m & ~missed).any() else np.nan))
    ln = pd.DataFrame(rows)
    ln.to_csv(os.path.join(OUT, f"loss_compare_{otag}_low_nirv.csv"), index=False, float_format="%.5g")
    # missed rate by NIRv tercile and dead-tree bin for every loss window (same terciles)
    rows = []
    for w in ("w5", "w10", "all"):
        miss_w = mort & ~fl[("Either product", w)]
        for tl in ("Low NIRv", "Medium NIRv", "High NIRv"):
            for b in [(a.min_trees, np.inf)] + tb:
                m = (n >= b[0]) & (n <= b[1]) & (terc == tl)
                rows.append(dict(window=w, nirv_tercile=tl, nirv_cut_low_med=t3[0], nirv_cut_med_high=t3[1],
                                 trees="all ≥ %g" % a.min_trees if b == (a.min_trees, np.inf) else lab(b),
                                 hectares=int(m.sum()), missed=float(miss_w[m].mean()) if m.any() else np.nan))
    lnw = pd.DataFrame(rows)
    lnw.to_csv(os.path.join(OUT, f"loss_compare_{otag}_low_nirv_windows.csv"), index=False, float_format="%.5g")
    print("missed rate by NIRv tercile per window:")
    print(lnw.pivot_table(index=["window", "nirv_tercile"], columns="trees", values="missed", sort=False).round(3).to_string())
    print(f"\nlow-NIRv test: NIRv terciles of mortality hectares cut at {t3[0]:.3f}, {t3[1]:.3f}")
    print("missed rate (neither product, w5) by NIRv tercile and dead-tree bin:")
    print(ln[ln.landcover == "All"].pivot_table(index="nirv_tercile", columns="trees", values="missed", sort=False)
          .round(3).to_string())
    print("missed rate and hectares by NIRv tercile and dominant LCMS land cover (all mortality hectares):")
    sub = ln[ln.trees.str.startswith("all")]
    print(sub.pivot_table(index="landcover", columns="nirv_tercile", values="missed", sort=False).round(3).to_string())
    print(sub.pivot_table(index="landcover", columns="nirv_tercile", values="hectares", sort=False).to_string())
    print("median share of detections with conf >= 0.5, missed vs flagged:")
    print(sub[sub.landcover == "All"][["nirv_tercile", "hectares", "missed", "conf50_missed", "conf50_flagged"]]
          .round(3).to_string(index=False), flush=True)

    # 4. agreement raster
    agr = np.full(h.shape, 255, np.uint8)
    agr[R, C] = np.where(missed, 2, np.where(mort, 1, 0))
    prof = dict(driver="GTiff", width=h.width, height=h.height, count=1, dtype="uint8", crs=h.crs, transform=h.transform,
                nodata=255, compress="deflate", tiled=True, blockxsize=512, blockysize=512)
    dst = os.path.join(OUT, f"loss_compare_{otag}_agreement.tif")
    with rasterio.open(dst, "w", **prof) as o:
        o.write(agr, 1)
        o.set_band_description(1, f"0 n_trees<{a.min_trees:g}; 1 mortality flagged by Hansen or LCMS loss {y - 5}-{y}; 2 missed")
    print(f"wrote {dst}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK})
    plot_by_trees(bt, a, otag, plt)
    plot_by_nirv(bn, a, otag, plt)
    plot_by_nirv_windows(bnw, a, otag, plt)
    plot_low_nirv(ln, a, otag, plt)
    plot_map(agr, h, a, otag, plt)


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot_by_trees(bt, a, tag, plt):
    wins = {"w5": f"{a.year - 5}–{a.year}", "w10": f"{a.year - 10}–{a.year}", "all": f"any year to {a.year}"}
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True, facecolor=SURF)
    xl = [lab(b) for b in BINS]
    for ax, (w, wl) in zip(axs, wins.items()):
        for nm, (c, _) in PROD.items():
            s = bt[(bt.window == w) & (bt["product"] == nm)].set_index("trees").loc[xl]
            ax.plot(range(len(xl)), s.share_flagged * 100, color=c, lw=2.6 if nm == "Either product" else 1.8,
                    marker="o", ms=6, mec=SURF, mew=1.5, label=nm)
            if nm == "Either product":
                for i, val in enumerate(s.share_flagged * 100):
                    ax.annotate(f"{val:.0f}%", (i, val), textcoords="offset points", xytext=(0, 8), ha="center",
                                fontsize=8, color=INK)
        style(ax)
        ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl)
        ax.set_xlabel("Dead trees per hectare (NAIP)")
        ax.set_title(f"Loss mapped {wl}", loc="left", fontsize=11, fontweight="bold")
    axs[0].set_ylabel("Hectares flagged by the loss product (%)")
    axs[0].set_ylim(0, None)
    axs[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle(f"{tag.replace('_', ' ')}: share of hectares where Landsat loss products map loss, by NAIP dead-tree count",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, f"Flagged = product loss on ≥ {a.flag_frac:g} of the hectare in the window; Hansen GFC v1.13, "
             "LCMS v2025-11 (any vegetation loss; insect/disease/drought = classes 10–12); fully imaged, water-masked hectares",
             color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    png = os.path.join(OUT, f"loss_compare_{tag}_by_trees.png")
    fig.savefig(png, dpi=200, facecolor=SURF)
    print(f"wrote {png}", flush=True)


def plot_by_nirv(bn, a, tag, plt):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURF)
    cols = ["#9ec5f0", "#2a78d6", "#0b3d7a"]          # sequential: more dead trees = darker
    for (t, s), c in zip(bn.groupby("trees", sort=False), cols):
        axs[0].plot(s.nirv_median, s.flag_either * 100, color=c, lw=2, marker="o", ms=5, mec=SURF, mew=1.2,
                    label=f"{t} dead trees/ha")
        axs[1].plot(s.nirv_median, s.treemix_share * 100, color=c, lw=2, marker="o", ms=5, mec=SURF, mew=1.2)
        axs[1].plot(s.nirv_median, s.barren_share * 100, color=c, lw=1.4, ls="--", marker="s", ms=4, mec=SURF, mew=1)
    for ax in axs:
        style(ax)
        ax.set_xlabel("Peak-summer NIRv of the hectare (decile medians)")
        ax.set_ylim(0, None)
    axs[0].set_ylabel("Flagged by Hansen or LCMS loss (%)")
    axs[0].set_title(f"Mortality hectares flagged by a loss product, {a.year - 5}–{a.year}", loc="left", fontsize=11,
                     fontweight="bold")
    axs[1].set_ylabel("Share of hectares by dominant LCMS land cover (%)")
    axs[1].set_title("Land cover: solid = shrubs/grass & trees, dashed = barren (& trees)", loc="left", fontsize=11,
                     fontweight="bold")
    axs[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle(f"{tag.replace('_', ' ')}: is NAIP mortality missed by Landsat loss products at high or low NIRv?",
                 x=0.01, ha="left",
                 fontsize=12)
    fig.text(0.01, 0.905, f"Hectares with ≥ {a.min_trees:g} NAIP dead trees, split into NIRv deciles; points at the decile "
             "median NIRv", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    png = os.path.join(OUT, f"loss_compare_{tag}_by_nirv.png")
    fig.savefig(png, dpi=200, facecolor=SURF)
    print(f"wrote {png}", flush=True)


def plot_by_nirv_windows(bnw, a, tag, plt):
    """Grid: rows = product (Hansen, LCMS any loss, either), columns = loss window; lines = dead-tree bins."""
    wins = {"w5": f"{a.year - 5}–{a.year}", "w10": f"{a.year - 10}–{a.year}", "all": f"any year to {a.year}"}
    prods = ["Hansen GFC loss", "LCMS any loss", "Either product"]
    cols = ["#9ec5f0", "#2a78d6", "#0b3d7a"]
    fig, axs = plt.subplots(3, 3, figsize=(14, 11), sharex=True, sharey=True, facecolor=SURF)
    for i, p in enumerate(prods):
        for j, (w, wl) in enumerate(wins.items()):
            ax = axs[i, j]
            sub = bnw[(bnw["product"] == p) & (bnw.window == w)]
            for (t, s), c in zip(sub.groupby("trees", sort=False), cols):
                ax.plot(s.nirv_median, s.share_flagged * 100, color=c, lw=2, marker="o", ms=4.5, mec=SURF, mew=1.1,
                        label=f"{t} dead trees/ha")
            style(ax)
            ax.set_ylim(0, 102)
            if i == 0:
                ax.set_title(f"Loss mapped {wl}", loc="left", fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{p}\n\nMortality hectares flagged (%)", fontsize=9.5)
            if i == 2:
                ax.set_xlabel("Peak-summer NIRv (decile medians)")
    axs[0, 0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle(f"{tag.replace('_', ' ')}: NAIP mortality hectares flagged by Landsat loss products, by NIRv and loss window",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.955, f"Hectares with ≥ {a.min_trees:g} NAIP dead trees split into NIRv deciles; flagged = product loss on "
             f"≥ {a.flag_frac:g} of the hectare in the window; Hansen GFC v1.13 (from 2001), LCMS v2025-11 any vegetation "
             "loss (from 1985)", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    png = os.path.join(OUT, f"loss_compare_{tag}_by_nirv_windows.png")
    fig.savefig(png, dpi=200, facecolor=SURF)
    print(f"wrote {png}", flush=True)


def plot_low_nirv(ln, a, tag, plt):
    """Missed rate by NIRv tercile: left within dead-tree bins, right by dominant LCMS land cover."""
    terc = ["Low NIRv", "Medium NIRv", "High NIRv"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), facecolor=SURF, gridspec_kw=dict(width_ratios=[1, 1.6, 1]))
    al = ln[ln.landcover == "All"]
    cols = ["#9ec5f0", "#2a78d6", "#0b3d7a"]
    tbs = [t for t in dict.fromkeys(al.trees) if not t.startswith("all")]
    xs = np.arange(len(terc))
    wdt = 0.26
    for i, (t, c) in enumerate(zip(tbs, cols)):
        s = al[al.trees == t].set_index("nirv_tercile").reindex(terc)
        axs[0].bar(xs + (i - 1) * wdt, s.missed * 100, width=wdt - 0.02, color=c, label=f"{t} dead trees/ha")
    axs[0].set_xticks(xs); axs[0].set_xticklabels(terc)
    axs[0].set_ylabel("Mortality hectares missed by both products (%)")
    axs[0].set_title("Missed rate by NIRv tercile", loc="left", fontsize=11, fontweight="bold")
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    sub = ln[ln.trees.str.startswith("all") & (ln.landcover != "All") & (ln.hectares >= 200)]
    lcs = [c for c in LC_ORDER if c in set(sub.landcover)]
    tc = ["#c7dcf3", "#6fa3e3", "#1f5fae"]
    ys = np.arange(len(lcs))
    for i, (t, c) in enumerate(zip(terc, tc)):
        s = sub[sub.nirv_tercile == t].set_index("landcover").reindex(lcs)
        axs[1].barh(ys + (i - 1) * wdt, s.missed * 100, height=wdt - 0.02, color=c, label=t)
        for y_, m_, hh in zip(ys + (i - 1) * wdt, s.missed * 100, s.hectares):
            if np.isfinite(m_):
                axs[1].text(m_ + 1, y_, f"{int(hh):,} ha", va="center", fontsize=6.5, color=MUTED)
    axs[1].set_yticks(ys); axs[1].set_yticklabels(lcs); axs[1].invert_yaxis()
    axs[1].set_xlabel("Missed by both products (%)")
    axs[1].set_title(f"By dominant LCMS land cover {a.year} (≥ {a.min_trees:g} dead trees/ha)", loc="left", fontsize=11,
                     fontweight="bold")
    axs[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    s = al[al.trees.str.startswith("all")].set_index("nirv_tercile").reindex(terc)
    axs[2].bar(xs - 0.2, s.conf50_flagged * 100, width=0.38, color="#9ec5f0", label="Flagged by a product")
    axs[2].bar(xs + 0.2, s.conf50_missed * 100, width=0.38, color="#1f5fae", label="Missed by both")
    axs[2].set_xticks(xs); axs[2].set_xticklabels(terc)
    axs[2].set_ylabel("Median share of detections with confidence ≥ 0.5 (%)")
    axs[2].set_title("NAIP detection confidence", loc="left", fontsize=11, fontweight="bold")
    axs[2].legend(frameon=False, fontsize=8.5, loc="lower right")
    for ax in axs:
        style(ax)
    axs[1].grid(axis="y", visible=False); axs[0].grid(axis="x", visible=False); axs[2].grid(axis="x", visible=False)
    fig.suptitle(f"{tag.replace('_', ' ')}: are Landsat loss products missing NAIP mortality on sparse, low-NIRv land?",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, f"Hectares with ≥ {a.min_trees:g} NAIP dead trees; NIRv terciles of these hectares (peak-summer NIRv); "
             f"missed = no Hansen or LCMS loss on ≥ {a.flag_frac:g} of the hectare, {a.year - 5}–{a.year}; land-cover bars "
             "with ≥ 200 ha", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    png = os.path.join(OUT, f"loss_compare_{tag}_low_nirv.png")
    fig.savefig(png, dpi=200, facecolor=SURF)
    print(f"wrote {png}", flush=True)


def plot_map(agr, h, a, tag, plt):
    import geopandas as gpd
    from matplotlib.colors import LinearSegmentedColormap
    K = 10
    H2, W2 = -(-h.height // K) * K, -(-h.width // K) * K
    pad = np.full((H2, W2), 255, np.uint8)
    pad[:h.height, :h.width] = agr
    blk = pad.reshape(H2 // K, K, W2 // K, K)
    flagged = (blk == 1).sum(axis=(1, 3)).astype(float)
    missed = (blk == 2).sum(axis=(1, 3)).astype(float)
    data = (blk != 255).any(axis=(1, 3))
    tot = flagged + missed
    share = np.where(tot >= 5, missed / np.maximum(tot, 1) * 100, np.nan)
    ext = (h.transform.c, h.transform.c + W2 * 100, h.transform.f - H2 * 100, h.transform.f)
    try:
        b = gpd.read_file(BOUND)
        col = [c for c in b.columns if c.upper() in ("STUSPS", "STATE", "ST")]
        b = b[b[col[0]] == a.state] if col else b
    except Exception:
        b = None
    cmap = LinearSegmentedColormap.from_list("blue", ["#dbe9f8", "#2a78d6", "#0b2f5e"])
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.2), facecolor=SURF)
    for ax, arr, ttl, lbl, vmax in ((axs[0], np.where(data & (missed > 0), missed, np.nan),
                                     f"Missed mortality hectares per km² (≥ {a.min_trees:g} dead trees, no loss mapped)",
                                     "hectares per km²", 100),
                                    (axs[1], share, "Share of mortality hectares missed by both products",
                                     "% of mortality hectares (km² cells with ≥ 5)", 100)):
        ax.set_facecolor(SURF)
        ax.imshow(np.where(data, 0, np.nan), extent=ext, cmap=LinearSegmentedColormap.from_list("g", [GRID, GRID]),
                  interpolation="nearest")
        im = ax.imshow(arr, extent=ext, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        if b is not None:
            b.boundary.plot(ax=ax, color=MUTED, lw=0.6)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(ttl, loc="left", fontsize=10.5, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01)
        cb.set_label(lbl, color=MUTED); cb.outline.set_visible(False)
    fig.suptitle(f"{tag.replace('_', ' ')}: NAIP-detected mortality not mapped as loss by Hansen GFC or LCMS "
                 f"({a.year - 5}–{a.year})", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.92, "Grey = imaged, no missed mortality; 1 km cells", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    png = os.path.join(OUT, f"loss_compare_{tag}_map.png")
    fig.savefig(png, dpi=200, facecolor=SURF)
    print(f"wrote {png}", flush=True)


if __name__ == "__main__":
    main()
