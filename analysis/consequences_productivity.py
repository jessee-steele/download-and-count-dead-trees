#!/usr/bin/env python3
"""
Consequences pilot, topic 1: productivity and resilience after tree mortality (Oregon, Colorado).

Inputs: sample_<ST>.csv (consequences_sample.py; hectares in 8 km sites, strata by dead trees/ha in the NAIP
year Y: control 0-1, 5-24, 25-49, 50-99, >= 100; fire-excluded, May-Aug imagery) and landsat_<ST>.csv
(consequences_landsat_pc.py: annual 15 Jun - 15 Sep median NIRv / SAVI per hectare, 1990-2024).

Design: difference-in-differences against matched local controls. For each mortality hectare, controls = the
--k (5) control hectares of the same site with the closest baseline index (mean 1990-1999); gap_t = index_t -
mean(controls_t); effect_t = gap_t - mean(gap over the baseline years). Index values are also expressed relative
to the matched controls' baseline mean (effect %).
Per hectare: max_drop (most negative effect, 2000-2024; year), current (mean effect 2022-2024),
recovered = current - max_drop, recovery_frac = 1 - current / max_drop (only where max_drop < -0.01).
Groups: dead-tree stratum; NAIP-year NIRv tercile of the mortality hectares (the "green understory" split).
Oregon event study: onset = first NAIP year (2014, 2016, 2020, 2022) with >= 25 dead trees after <= 5 in the
previous NAIP year; effects aligned on years since the onset year.
95 % intervals: bootstrap over sites (--boot 300).

Outputs in _analysis/consequences/productivity/: hectares_<ST>.csv (per-hectare metrics), trajectories.csv,
event_study_OR.csv, summary.csv, dose_response.csv, figures prod_*.png (R: consequences_productivity.R).
"""
import argparse
import os

import numpy as np
import pandas as pd

D = "/scratch/rxv7nr/naip_pc/_analysis/consequences"
OUT = os.path.join(D, "productivity")
STRATA = ["d05_24", "d25_49", "d50_99", "d100p"]
SLAB = {"d05_24": "5–24", "d25_49": "25–49", "d50_99": "50–99", "d100p": "≥100"}
BASE = range(1990, 2000)
CUR = range(2022, 2025)
INK, MUTED, GRID, SURF = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
BLUES = ["#c7dcf3", "#6fa3e3", "#2a78d6", "#0b3d7a"]


def effects(st, idx, k, rng):
    s = pd.read_csv(os.path.join(D, f"sample_{st}.csv"))
    ls = pd.read_csv(os.path.join(D, f"landsat_{st}.csv"))
    wide = ls.pivot(index="id", columns="year", values=idx)
    years = list(wide.columns)
    s = s[s.id.isin(wide.index)].set_index("id")
    W = wide.loc[s.index].to_numpy()
    base = np.nanmean(W[:, [years.index(y) for y in BASE]], axis=1)
    s["base"] = base
    rows, eff = [], []
    for site, g in s.groupby("block"):
        c = g[g.stratum == "control"]
        m = g[g.stratum != "control"]
        if len(c) < 3 or not len(m):
            continue
        ci = s.index.get_indexer(c.index)
        Wc, bc = W[ci], base[ci]
        for hid, r in m.iterrows():
            i = s.index.get_loc(hid)
            if not np.isfinite(base[i]):
                continue
            order = np.argsort(np.abs(bc - base[i]))
            sel = order[:k]
            ctrl = np.nanmean(Wc[sel], axis=0)
            gap = W[i] - ctrl
            e = gap - np.nanmean(gap[[years.index(y) for y in BASE]])
            cb = np.nanmean(bc[sel])
            eff.append(e)
            rows.append(dict(id=hid, state=st, site=site, stratum=r.stratum, n_trees=r.n_trees,
                             nirv_naip=r.nirv_summer, treecover2000=r.treecover2000, base=base[i], ctrl_base=cb,
                             **({f"n_{y}": r[f"n_{y}"] for y in (2012, 2014, 2016, 2020, 2022)} if st == "OR" else {})))
    h = pd.DataFrame(rows)
    E = np.array(eff)
    yi = np.array(years)
    post = yi >= 2000
    mins = np.where(np.isfinite(E[:, post]), E[:, post], np.inf)
    h["max_drop"] = np.where(np.isfinite(mins).any(1), mins.min(1), np.nan)
    h["max_drop_year"] = yi[post][np.argmin(mins, axis=1)]
    h["current"] = np.nanmean(E[:, [years.index(y) for y in CUR]], axis=1)
    h["recovered"] = h.current - h.max_drop
    h["recovery_frac"] = np.where(h.max_drop < -0.01, 1 - h.current / h.max_drop, np.nan)
    h["current_pct"] = 100 * h.current / h.ctrl_base
    h["max_drop_pct"] = 100 * h.max_drop / h.ctrl_base
    t = np.nanpercentile(h.nirv_naip, [100 / 3, 200 / 3])
    h["nirv_tercile"] = np.where(h.nirv_naip <= t[0], "Low", np.where(h.nirv_naip <= t[1], "Medium", "High"))
    return h, E, years


def site_boot(df, col, by, boot, rng):
    """Mean of col by group with a site bootstrap 95 % interval."""
    out = []
    for key, g in df.groupby(by, sort=False):
        sm = g.groupby("site")[col].agg(["sum", "count"])
        est = sm["sum"].sum() / sm["count"].sum()
        bs = []
        for _ in range(boot):
            pick = sm.sample(len(sm), replace=True, random_state=int(rng.integers(1e9)))
            bs.append(pick["sum"].sum() / pick["count"].sum())
        out.append(dict(zip(by if isinstance(by, list) else [by], key if isinstance(key, tuple) else (key,)),
                        mean=est, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5), n=int(sm["count"].sum()),
                        sites=len(sm)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", default="OR,CO")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(OUT, exist_ok=True)
    traj, summ, dose, ev = [], [], [], []
    for idx in ("nirv", "savi"):
        for st in a.states.split(","):
            if not os.path.exists(os.path.join(D, f"landsat_{st}.csv")):
                print(f"{st}: no landsat_{st}.csv yet; skipped")
                continue
            h, E, years = effects(st, idx, a.k, rng)
            h.insert(2, "index", idx)
            if idx == "nirv":
                h.to_csv(os.path.join(OUT, f"hectares_{st}.csv"), index=False, float_format="%.5g")
            Ed = pd.DataFrame(E, columns=years)
            Ed["stratum"], Ed["site"] = h.stratum.values, h.site.values
            long = Ed.melt(id_vars=["stratum", "site"], var_name="year", value_name="effect").dropna()
            tr = site_boot(long, "effect", ["stratum", "year"], 100, rng)
            tr.insert(0, "state", st); tr.insert(1, "index", idx)
            traj.append(tr)
            for col in ("max_drop", "current", "recovered", "max_drop_pct", "current_pct", "recovery_frac"):
                sb = site_boot(h.dropna(subset=[col]), col, "stratum", a.boot, rng)
                sb.insert(0, "state", st); sb.insert(1, "index", idx); sb.insert(2, "metric", col)
                summ.append(sb)
                sd = site_boot(h.dropna(subset=[col]), col, ["stratum", "nirv_tercile"], a.boot // 3, rng)
                sd.insert(0, "state", st); sd.insert(1, "index", idx); sd.insert(2, "metric", col)
                dose.append(sd)
            if st == "OR":
                ny = [2012, 2014, 2016, 2020, 2022]
                onset = np.full(len(h), -1)
                for prev, cur in zip(ny[:-1], ny[1:]):
                    hit = (onset < 0) & (h[f"n_{cur}"].to_numpy() >= 25) & (h[f"n_{prev}"].to_numpy() <= 5)
                    onset[hit] = cur
                h["onset"] = onset
                for o in ny[1:]:
                    sel = onset == o
                    if sel.sum() < 30:
                        continue
                    sub = Ed[sel].copy()
                    lg = sub.melt(id_vars=["stratum", "site"], var_name="year", value_name="effect").dropna()
                    lg["rel_year"] = lg.year.astype(int) - o
                    lg["onset"] = o
                    es = site_boot(lg, "effect", ["onset", "rel_year"], 100, rng)
                    es.insert(0, "index", idx)
                    ev.append(es)
                print(f"OR {idx}: onset years " + ", ".join(f"{o}: {(onset == o).sum()}" for o in ny[1:]), flush=True)
            print(f"\n{st} {idx}: {len(h):,} mortality hectares in {h.site.nunique()} sites")
            print(pd.concat(summ)[lambda d: (d.state == st) & (d["index"] == idx)].round(4).to_string(index=False), flush=True)
    traj, summ, dose = pd.concat(traj), pd.concat(summ), pd.concat(dose)
    def order(d):
        d = d.assign(_s=d.stratum.map(STRATA.index))
        keys = [c for c in ("state", "index", "metric", "nirv_tercile", "_s", "year") if c in d]
        return d.sort_values(keys, kind="stable").drop(columns="_s")
    traj, summ, dose = order(traj), order(summ), order(dose)
    traj.to_csv(os.path.join(OUT, "trajectories.csv"), index=False, float_format="%.5g")
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False, float_format="%.5g")
    dose.to_csv(os.path.join(OUT, "dose_response.csv"), index=False, float_format="%.5g")
    if ev:
        ev = pd.concat(ev)
        ev.to_csv(os.path.join(OUT, "event_study_OR.csv"), index=False, float_format="%.5g")
    plot(traj, summ, dose, ev if len(ev) else None)


def style(ax):
    ax.set_facecolor(SURF); ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot(traj, summ, dose, ev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK})
    states = list(dict.fromkeys(traj.state))
    # 1. trajectories
    fig, axs = plt.subplots(1, len(states), figsize=(7 * len(states), 4.8), sharey=True, squeeze=False, facecolor=SURF)
    for ax, st in zip(axs[0], states):
        for s, c in zip(STRATA, BLUES):
            q = traj[(traj.state == st) & (traj["index"] == "nirv") & (traj.stratum == s)].sort_values("year")
            ax.fill_between(q.year.astype(int), q.lo, q.hi, color=c, alpha=0.25, lw=0)
            ax.plot(q.year.astype(int), q["mean"], color=c, lw=2, label=f"{SLAB[s]} dead trees/ha")
        ax.axhline(0, color=MUTED, lw=1)
        ax.axvspan(1990, 1999, color=GRID, alpha=0.5, lw=0)
        style(ax)
        ax.set_title(f"{st}", loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Year")
    axs[0][0].set_ylabel("NIRv change vs matched local controls\n(relative to 1990–1999)")
    axs[0][0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("Topic 1 – summer greenness (NIRv) of hectares with NAIP-detected mortality, vs nearby controls",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.9, "Difference-in-differences: each mortality hectare minus its 5 baseline-matched controls in the same "
             "8 km site; grey = baseline years; bands = 95 % site-bootstrap intervals; fire-excluded, May–Aug NAIP",
             color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(OUT, "prod_trajectories.png"), dpi=180, facecolor=SURF)
    plt.close(fig)
    # 2. dose-response by NIRv tercile (current deficit and maximum drop, % of control baseline)
    fig, axs = plt.subplots(len(states), 2, figsize=(13, 4.3 * len(states)), squeeze=False, facecolor=SURF)
    for i, st in enumerate(states):
        for j, metric in enumerate(("max_drop_pct", "current_pct")):
            ax = axs[i][j]
            q = dose[(dose.state == st) & (dose["index"] == "nirv") & (dose.metric == metric)]
            for t, c in zip(("Low", "Medium", "High"), ["#c7dcf3", "#6fa3e3", "#0b3d7a"]):
                g = q[q.nirv_tercile == t].set_index("stratum").reindex(STRATA)
                x = np.arange(len(STRATA))
                ax.errorbar(x, g["mean"], yerr=[g["mean"] - g.lo, g.hi - g["mean"]], color=c, marker="o", ms=6, lw=1.8,
                            capsize=3, label=f"{t} NIRv in NAIP year")
            ax.axhline(0, color=MUTED, lw=1)
            ax.set_xticks(range(len(STRATA))); ax.set_xticklabels([SLAB[s] for s in STRATA])
            style(ax)
            ax.set_title(f"{st}: " + ("maximum drop since 2000" if j == 0 else "current difference (2022–2024)"),
                         loc="left", fontsize=11, fontweight="bold")
            ax.set_ylabel("NIRv vs controls (% of baseline)")
            ax.set_xlabel("Dead trees per hectare (NAIP)")
    axs[0][0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Topic 1 – how much greenness is lost and how much remains lost, by mortality and greenness",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "prod_dose_response.png"), dpi=180, facecolor=SURF)
    plt.close(fig)
    # 3. Oregon event study
    if ev is not None:
        fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURF)
        cols = dict(zip([2014, 2016, 2020, 2022], BLUES))
        for o, g in ev[ev["index"] == "nirv"].groupby("onset"):
            g = g.sort_values("rel_year")
            ax.fill_between(g.rel_year, g.lo, g.hi, color=cols[o], alpha=0.25, lw=0)
            ax.plot(g.rel_year, g["mean"], color=cols[o], lw=2, label=f"mortality first seen in NAIP {o}")
        ax.axhline(0, color=MUTED, lw=1); ax.axvline(0, color=MUTED, lw=1, ls="--")
        style(ax)
        ax.set_xlabel("Years since the NAIP year mortality was first seen")
        ax.set_ylabel("NIRv change vs matched controls")
        ax.set_title("Oregon: greenness around the onset of mortality", loc="left", fontsize=11, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "prod_event_study_OR.png"), dpi=180, facecolor=SURF)
        plt.close(fig)
    print("wrote figures in", OUT)


if __name__ == "__main__":
    main()
