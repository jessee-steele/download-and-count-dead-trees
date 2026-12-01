#!/usr/bin/env python3
"""
One-off analysis: sister of or_stable_nirv_by_level.py (pooled version). Oregon hectares split by NIRv change
2012 -> 2022 into three classes, and within each the dead-tree trajectories by dead-tree change:
  NIRv class   Stable NIRv (|change| <= --nirv_margin), Decreased NIRv (< -margin), Increased NIRv (> +margin)
  dead trees   All, increased, stable, decreased by the change y0 -> y1, per rule in --tree_rules (default 'model';
               method: analysis/METHODS_dead_tree_change.md):
               a number t = fixed margin (> +t, +-t, < -t dead trees/ha; files without suffix for t = 5, else _t<t>);
               'model' = statistically informed, count-dependent margin (_tmodel): a change is real when
               |change| > z * sqrt(2) * SD(n_mean), n_mean = (n_y0 + n_y1) / 2, SD(n) the
               per-hectare count error of the ensemble on the labelled test hectares, SD(n) = sqrt(s0^2 + phi n + (c n)^2)
               (evaluation/per_ha_ensemble_md1_6m.csv; errors of the two years assumed independent)
               Several rules -> also or_tree_margin_sensitivity<tag>.csv (all rules, column tree_rule).
Defaults: NIRv margin 0.03 (about the central 68 % of the change on hectares with no dead trees), summer NIRv (step 12: median of clear Landsat observations 1 Jul - 31 Aug of
each NAIP year), hectares with NLCD 1985 forest >= 0.5, dead-tree margin 5.
Also writes the NIRv-change histogram: or_nirv_change_hist<tag>.csv (bin counts) and .png.

Output: /scratch/rxv7nr/naip_pc/_analysis/or_timeseries/or_nirv_change_classes<tag>.csv, one row per
NIRv class x dead-tree group x year: nirv_class, group, year, hectares, mean, std, median, p10, p25, p75, p90,
nirv_band, forest_min, nirv_margin, tree_margin. Plot: or_nirv_change_classes.R. Run through sbatch.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import or_stable_nirv_by_level as L  # noqa: E402


ERR_CSV = os.path.expanduser("~/download-and-count-dead-trees/evaluation/per_ha_ensemble_md1_6m.csv")
ERR_BINS = [0, 1, 3, 6, 11, 21, 41, 81, 10000]


def fit_error_model(path=ERR_CSV):
    """Per-hectare count error of the ensemble on the 137 test patches (546 full hectares): fit
    SD(error | n) = sqrt(s0^2 + phi n + (c n)^2) (floor + Poisson-like + proportional) to the binned error SDs
    (least squares in log SD, weights sqrt(hectares))."""
    import pandas as pd
    from scipy.optimize import least_squares
    e = pd.read_csv(path)
    a, err = e.actual.to_numpy(float), (e.predicted - e.actual).to_numpy(float)
    rows = []
    for lo, hi in zip(ERR_BINS[:-1], ERR_BINS[1:]):
        m = (a >= lo) & (a < hi)
        rows.append((a[m].mean(), err[m].std(), m.sum(), err[m].mean()))
    nb, sd, cnt, bias = map(np.array, zip(*rows))
    sdf = lambda p, x: np.sqrt(p[0] ** 2 + p[1] * x + (p[2] * x) ** 2)
    res = least_squares(lambda p: np.sqrt(cnt) * (np.log(sdf(p, nb)) - np.log(sd)),
                        x0=[0.7, 1.0, 0.3], bounds=([0.01, 0, 0], [20, 50, 5]))
    s0, phi, c = res.x
    print(f"per-hectare count error ({len(a)} test hectares; ensemble, 6 m): "
          f"SD(n) = sqrt({s0:.2f}^2 + {phi:.2f} n + ({c:.3f} n)^2)", flush=True)
    for k in range(len(nb)):
        print(f"   true {ERR_BINS[k]:>2}-{ERR_BINS[k + 1] - 1:<4} ({cnt[k]:>3} ha, mean {nb[k]:6.1f}): bias {bias[k]:+6.2f}, "
              f"SD {sd[k]:6.2f}, fitted {sdf(res.x, nb[k]):6.2f}", flush=True)
    return s0, phi, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--y0", type=int, default=2012)
    ap.add_argument("--y1", type=int, default=2022)
    ap.add_argument("--nirv_margin", type=float, default=0.03)
    ap.add_argument("--tree_rules", default="model",
                    help="comma list of dead-tree change rules: numbers = fixed margins (dead trees/ha), 'model' = "
                         "beyond the 95 %% noise range of a change, z * sqrt(2) * SD(n_mean) from the test-set error model")
    ap.add_argument("--z", type=float, default=1.96)
    ap.add_argument("--forest_min", type=float, default=0.5)
    ap.add_argument("--nirv_band", choices=["matched", "summer"], default="summer")
    ap.add_argument("--no_hist", action="store_true")
    a = ap.parse_args()
    import pandas as pd
    import rasterio
    from rasterio.windows import from_bounds
    tag = ("_forest1985" if a.forest_min > 0 else "") + ("_summer" if a.nirv_band == "summer" else "") + \
        f"_m{a.nirv_margin:g}".replace(".", "p")
    s = rasterio.open(L.STACK)
    d = list(s.descriptions)
    r = lambda b: s.read(d.index(b) + 1)
    dv = r(f"nirv_{a.nirv_band}_{a.y1}") - r(f"nirv_{a.nirv_band}_{a.y0}")
    ok = np.isfinite(dv)
    if a.forest_min > 0:
        with rasterio.open(L.FOREST85) as fs:
            win = from_bounds(*s.bounds, transform=fs.transform).round_offsets().round_lengths()
            ff = fs.read(1, window=win, boundless=True, fill_value=np.nan)
        assert ff.shape == (s.height, s.width), ff.shape
        ok &= np.nan_to_num(ff, nan=-1) >= a.forest_min
    print(f"{int(ok.sum()):,} hectares (forest >= {a.forest_min:g}, {a.nirv_band} NIRv in {a.y0} and {a.y1})", flush=True)
    vm = a.nirv_margin
    dvo = dv[ok]
    n = {y: r(f"n_trees_{y}")[ok].astype(np.float64) for y in L.YEARS}
    dn = n[a.y1] - n[a.y0]
    if not a.no_hist:
        # distribution of the NIRv change, all hectares and hectares with no dead trees in either year
        P = [1, 5, 10, 16, 25, 50, 75, 84, 90, 95, 99]
        quiet = (n[a.y0] == 0) & (n[a.y1] == 0)
        for name, x in (("all forest hectares", dvo), ("0 dead trees both years", dvo[quiet])):
            q = np.percentile(x, P)
            print(f"NIRv change {a.y0}->{a.y1}, {name} ({x.size:,} ha): mean {x.mean():+.4f}, SD {x.std():.4f}; "
                  + ", ".join(f"p{p} {v:+.3f}" for p, v in zip(P, q)), flush=True)
            ax = np.abs(x)
            print("   share with |change| <= " + ", ".join(f"{m:g}: {np.mean(ax <= m):.1%}" for m in
                                                           (0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1)), flush=True)
        hist(dvo, quiet, a, tag)
    classes = {"Stable NIRv": np.abs(dvo) <= vm, "Decreased NIRv": dvo < -vm, "Increased NIRv": dvo > vm}
    for c, cm in classes.items():
        print(f"{c}: {int(cm.sum()):,} hectares ({cm.mean():.1%}), mean NIRv change {dvo[cm].mean():+.4f}", flush=True)
    allres = []
    for rule in a.tree_rules.split(","):
        rule = rule.strip()
        if rule == "model":
            s0, phi, cc = fit_error_model()
            sdn = lambda x: np.sqrt(s0 ** 2 + phi * x + (cc * x) ** 2)
            nbar = (n[a.y0] + n[a.y1]) / 2
            thr = a.z * np.sqrt(2) * sdn(nbar)
            print(f"model threshold |change| > {a.z:g} x sqrt(2) x SD(mean count): " + ", ".join(
                f"n {v:g}: {a.z * np.sqrt(2) * sdn(v):.1f}" for v in (0, 1, 2, 5, 10, 20, 50, 100)),
                flush=True)
            groups = {"All hectares": np.ones(dn.size, bool),
                      "Dead trees increased (beyond noise)": dn > thr,
                      "Dead trees stable (within noise)": np.abs(dn) <= thr,
                      "Dead trees decreased (beyond noise)": dn < -thr}
            tm, rule_lab, sfx = np.nan, f"beyond the 95 % noise range (±{a.z:g}·√2·SD(n), SD(n) = √({s0:.2f}² + {phi:.2f}·n + ({cc:.3f}·n)²))", "_tmodel"
        else:
            tm = float(rule)
            groups = {"All hectares": np.ones(dn.size, bool),
                      f"Dead trees increased (> +{tm:g})": dn > tm,
                      f"Dead trees stable (±{tm:g})": np.abs(dn) <= tm,
                      f"Dead trees decreased (< −{tm:g})": dn < -tm}
            rule_lab, sfx = f"±{tm:g}", "" if tm == 5 else f"_t{tm:g}"
        rows = []
        for c, cm in classes.items():
            for g, gm in groups.items():
                m = cm & gm
                for y in L.YEARS:
                    x = n[y][m] if m.any() else np.array([np.nan])
                    rows.append(dict(nirv_class=c, group=g, year=y, hectares=int(m.sum()), mean=np.nanmean(x),
                                     std=np.nanstd(x, ddof=1) if x.size > 1 else np.nan, median=np.nanmedian(x),
                                     p10=np.nanpercentile(x, 10), p25=np.nanpercentile(x, 25),
                                     p75=np.nanpercentile(x, 75), p90=np.nanpercentile(x, 90),
                                     nirv_band=a.nirv_band, forest_min=a.forest_min, nirv_margin=vm, tree_margin=tm,
                                     tree_rule="model" if rule == "model" else f"{tm:g}", tree_rule_label=rule_lab))
        df = pd.DataFrame(rows)
        out = os.path.join(L.D, f"or_nirv_change_classes{tag}{sfx}.csv")
        df.to_csv(out, index=False, float_format="%.6g")
        allres.append(df)
        sh = df[(df.year == a.y0)].pivot_table(index="nirv_class", columns="group", values="hectares", sort=False)
        print(f"\ndead-tree rule {rule_lab}: hectares per group (share of the NIRv class)", flush=True)
        for c in classes:
            tot = sh.loc[c].iloc[0]
            print(f"   {c:<15} " + "; ".join(f"{L.short(g)} {int(v):,} ({v / tot:.0%})" for g, v in sh.loc[c].items()
                                             if not g.startswith("All")), flush=True)
        print("   wrote", out, flush=True)
    if len(allres) > 1:
        out = os.path.join(L.D, f"or_tree_margin_sensitivity{tag}.csv")
        pd.concat(allres).to_csv(out, index=False, float_format="%.6g")
        print("wrote", out, flush=True)


def hist(dvo, quiet, a, tag):
    """Histogram of the NIRv change, all hectares and hectares with no dead trees either year (shares per bin)."""
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edges = np.round(np.arange(-0.2, 0.2001, 0.005), 3)
    dvo = dvo.astype(np.float64)                 # float32 +-0.2 would fall just outside the end edges
    ca, _ = np.histogram(np.clip(dvo, -0.2, 0.2), edges)
    cq, _ = np.histogram(np.clip(dvo[quiet], -0.2, 0.2), edges)
    h = pd.DataFrame(dict(bin_lo=edges[:-1], bin_hi=edges[1:], hectares_all=ca, hectares_no_dead=cq,
                          share_all=ca / ca.sum(), share_no_dead=cq / cq.sum()))
    h.to_csv(os.path.join(L.D, f"or_nirv_change_hist{tag}.csv"), index=False, float_format="%.6g")
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": L.MUTED, "axes.labelcolor": L.INK,
                         "xtick.color": L.MUTED, "ytick.color": L.MUTED, "text.color": L.INK})
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=L.SURF)
    mid = (edges[:-1] + edges[1:]) / 2
    ax.bar(mid, 100 * h.share_all, width=0.005, color="#2a78d6", alpha=0.55, lw=0,
           label=f"All forest hectares ({dvo.size / 1e6:.2f} M)")
    ax.step(edges[:-1], 100 * h.share_no_dead, where="post", color=L.INK, lw=1.4,
            label=f"No dead trees in {a.y0} or {a.y1} ({int(quiet.sum()) / 1e6:.2f} M)")
    for m, ls in ((0.02, ":"), (a.nirv_margin, "--")):
        for sgn in (-1, 1):
            ax.axvline(sgn * m, color="#e07b28", lw=1.2, ls=ls)
        main = m == a.nirv_margin
        ax.text(m + 0.002 if main else -m - 0.002, ax.get_ylim()[1] * 0.92, f"±{m:g}", color="#e07b28", fontsize=9,
                ha="left" if main else "right")
    ax.set_xlim(-0.2, 0.2)
    ax.set_xlabel(f"Change in {a.nirv_band} NIRv, {a.y0} → {a.y1} (values beyond ±0.2 in the end bins)")
    ax.set_ylabel("Share of hectares (%) per 0.005 bin")
    ax.set_title(f"OR: distribution of NIRv change {a.y0}–{a.y1}, 1-ha forest hectares (NLCD 1985 ≥ {a.forest_min:g})",
                 loc="left", fontsize=11)
    ax.set_facecolor(L.SURF); ax.grid(color=L.GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    png = os.path.join(L.D, f"or_nirv_change_hist{tag}.png")
    fig.savefig(png, dpi=200, facecolor=L.SURF)
    print("wrote", png, flush=True)


if __name__ == "__main__":
    main()
