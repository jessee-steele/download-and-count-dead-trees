#!/usr/bin/env python3
"""
Consequences pilot, topic 4: does tree mortality raise the probability of burning afterwards?

Exposure: dead trees per hectare in a base NAIP year B (Oregon: 2012, 2014, 2016, 2020 from the Oregon time-series
stack; Colorado: 2021 from the merged map). Outcome: inside an MTBS perimeter of a fire in B+1 .. 2024
(fires in B itself are ignored: NAIP is mid-year, so their order is unknown).
Population (frame_<ST>.npz): hectares not within 200 m of an MTBS perimeter 1984..B (mortality detection is not
robust to fire), NAIP of year B flown May 1 - Aug 31 (Oregon: acq_doy of that year from the stack).
Dead-tree bins: 0-4 (reference), 5-24, 25-49, 50-99, >= 100.

Confounding by place: fire is strongly clustered and fire regimes differ by region and forest density, so
hectares are compared only within strata = 50 km block x Hansen 2000 canopy-cover class (< 40, 40-70, >= 70 %):
  MH odds ratio   Mantel-Haenszel odds ratio of burning, bin vs reference, pooled over strata
  std risk        burn probability per bin, directly standardised to the reference bin's stratum distribution
95 % intervals from a block bootstrap (resampling 50 km blocks, --boot 200).
Outputs in _analysis/consequences/fire/: fire_<ST>.csv, fire_summary.png.
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = "/scratch/rxv7nr/naip_pc"
D = os.path.join(ROOT, "_analysis", "consequences")
OUT = os.path.join(D, "fire")
MERGED = os.path.join(ROOT, "_merged", "hectares_merged_md1_clipped_watermasked_forest1985.tif")
STACK = os.path.join(ROOT, "_analysis", "or_timeseries", "or_stack_2012_2014_2016_2020_2022.tif")
BINS = [("0–4", 0, 4), ("5–24", 5, 24), ("25–49", 25, 49), ("50–99", 50, 99), ("≥100", 100, np.inf)]
INK, MUTED, GRID, SURF = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
BLUES = ["#c7dcf3", "#6fa3e3", "#2a78d6", "#0b3d7a"]


def mh_and_std(df):
    """df: stratum, bin, burned (0/1). Returns {bin: (mh_or, std_risk)} and the reference risk."""
    t = df.groupby(["stratum", "bin"]).burned.agg(["sum", "count"]).unstack("bin")
    ref = BINS[0][0]
    res = {}
    if ("count", ref) not in t:
        return res
    for name, _, _ in BINS:
        if ("count", name) not in t:
            continue
        a, n1 = t[("sum", name)], t[("count", name)]
        c, n0 = t[("sum", ref)], t[("count", ref)]
        ok = (n1 > 0) & (n0 > 0)
        a, n1, c, n0 = a[ok], n1[ok], c[ok], n0[ok]
        N = n1 + n0
        num = (a * (n0 - c) / N).sum()
        den = ((n1 - a) * c / N).sum()
        mh = num / den if den > 0 else np.nan
        w = n0 / n0.sum()                          # standardise to the reference bin's strata
        std = float((a / n1 * w).sum())
        res[name] = (mh, std, int(n1.sum()), int(a.sum()))
    return res


def analyse(df, boot, rng):
    est = mh_and_std(df)
    blocks = df.block.unique()
    bs = {k: [] for k in est}
    groups = dict(tuple(df.groupby("block")))
    for _ in range(boot):
        pick = rng.choice(blocks, len(blocks), replace=True)
        b = pd.concat([groups[x].assign(stratum=groups[x].stratum + f"#{i}") for i, x in enumerate(pick)])
        r = mh_and_std(b)
        for k in est:
            if k in r:
                bs[k].append(r[k][:2])
    rows = []
    for k, (mh, std, n, nb) in est.items():
        arr = np.array(bs[k]) if bs[k] else np.full((1, 2), np.nan)
        rows.append(dict(bin=k, hectares=n, burned=nb, raw_risk=nb / n if n else np.nan, std_risk=std,
                         std_lo=np.nanpercentile(arr[:, 1], 2.5), std_hi=np.nanpercentile(arr[:, 1], 97.5),
                         mh_or=mh, or_lo=np.nanpercentile(arr[:, 0], 2.5), or_hi=np.nanpercentile(arr[:, 0], 97.5)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    import rasterio
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    T = rasterio.open(MERGED).transform
    allres = []
    for st, bases in (("OR", [2012, 2014, 2016, 2020]), ("CO", [2021])):
        with np.load(os.path.join(D, f"frame_{st}.npz")) as z:
            f = {k: z[k] for k in z.files}
        xs, ys = T * (f["col"] + 0.5, f["row"] + 0.5)
        xs, ys = np.asarray(xs), np.asarray(ys)
        block = (np.floor(xs / 50000).astype(int).astype(str) + "_" + np.floor(ys / 50000).astype(int).astype(str))
        tc = np.select([f["treecover2000"] < 40, f["treecover2000"] < 70], ["tc<40", "tc40-70"], "tc>=70")
        if st == "OR":
            with rasterio.open(STACK) as s:
                d = list(s.descriptions)
                r, c = rasterio.transform.rowcol(s.transform, xs, ys)
                r, c = np.asarray(r), np.asarray(c)
                doy = {yy: s.read(d.index(f"acq_doy_{yy}") + 1)[r, c] for yy in bases}
        for B in bases:
            n = f[f"n_{B}"] if st == "OR" else f["n_trees"]
            dB = doy[B] if st == "OR" else f["acq_doy"]
            before = (np.uint64(1) << np.uint64(B - 1984 + 1)) - np.uint64(1)
            after = ((np.uint64(1) << np.uint64(2024 - 1984 + 1)) - np.uint64(1)) & ~((np.uint64(1) << np.uint64(B - 1984 + 1)) - np.uint64(1))
            pop = np.isfinite(n) & ((f["fire_bits_buf"] & before) == 0) & (dB >= 121) & (dB <= 243)
            burned = (f["fire_bits"] & after) > 0
            b = np.full(n.size, "", object)
            for name, lo, hi in BINS:
                b[(n >= lo) & (n <= hi)] = name
            df = pd.DataFrame(dict(block=block[pop], stratum=(block[pop] + "|" + tc[pop]), bin=b[pop],
                                   burned=burned[pop].astype(int)))
            res = analyse(df, a.boot, rng)
            res.insert(0, "state", st); res.insert(1, "base_year", B)
            res.insert(2, "fire_years", f"{B + 1}-2024")
            allres.append(res)
            print(f"\n{st} base {B}: {pop.sum():,} hectares, burned {B + 1}-2024: {burned[pop].mean():.2%}")
            print(res.round(4).to_string(index=False), flush=True)
    out = pd.concat(allres, ignore_index=True)
    for st in ("OR", "CO"):
        out[out.state == st].to_csv(os.path.join(OUT, f"fire_{st}.csv"), index=False, float_format="%.5g")
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK})
    runs = list(out.groupby(["state", "base_year"], sort=False))
    cols = ["#9ec5f0", "#5f9be0", "#2a78d6", "#0b3d7a", "#e07b28"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), facecolor=SURF)
    xl = [b[0] for b in BINS]
    for ((st, B), g), c in zip(runs, cols):
        g = g.set_index("bin").reindex(xl)
        lab = f"{st} mortality {B} → fire {B + 1}–2024"
        x = np.arange(len(xl)) + (runs.index(((st, B), g.reset_index())) if False else 0)
        axs[0].errorbar(np.arange(len(xl)), g.std_risk * 100, yerr=[(g.std_risk - g.std_lo) * 100, (g.std_hi - g.std_risk) * 100],
                        color=c, marker="o", ms=6, lw=1.8, capsize=3, label=lab)
        axs[1].errorbar(np.arange(1, len(xl)), g.mh_or.iloc[1:], yerr=[g.mh_or.iloc[1:] - g.or_lo.iloc[1:], g.or_hi.iloc[1:] - g.mh_or.iloc[1:]],
                        color=c, marker="o", ms=6, lw=1.8, capsize=3, label=lab)
    axs[0].set_ylabel("Burned afterwards (%, standardised)")
    axs[0].set_title("Probability of burning after the NAIP year", loc="left", fontsize=11, fontweight="bold")
    axs[1].axhline(1, color=MUTED, lw=1, ls="--")
    axs[1].set_yscale("log")
    axs[1].set_ylabel("Odds ratio vs 0–4 dead trees/ha (Mantel–Haenszel)")
    axs[1].set_title("Odds of burning relative to low-mortality hectares", loc="left", fontsize=11, fontweight="bold")
    for ax in axs:
        ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl)
        ax.set_xlabel("Dead trees per hectare in the base year")
        ax.set_facecolor(SURF); ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Topic 4 – does tree mortality raise later fire risk? (MTBS fires; compared within 50 km blocks × "
                 "canopy class; 95 % block-bootstrap intervals)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "fire_summary.png"), dpi=180, facecolor=SURF)
    print("wrote", os.path.join(OUT, "fire_summary.png"))


if __name__ == "__main__":
    main()
