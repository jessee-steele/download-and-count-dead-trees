#!/usr/bin/env python3
"""
Consequences pilot, topic 5: snag (standing dead tree) habitat from the dead-tree maps (full coverage).

Hectares: frame_<ST>.npz (consequences_frame.py), fire-excluded (no MTBS perimeter within 200 m 1984..Y, LCMS
fire < 5 %) and NAIP flown May 1 - Aug 31 (same population as topics 1-3). Dead trees visible in NAIP are
mostly larger snags, but NAIP gives no diameters, so thresholds are reported as a range (snags/ha):
--thresholds 5,10,25,50.

Outputs in _analysis/consequences/habitat/:
  habitat_density.csv     per state: hectares, snag-density quantiles, area and share >= each threshold
  habitat_patches.csv     per state x threshold: patches of contiguous hectares (8-neighbour) >= threshold:
                          count, area in patches >= 10 / 100 / 1000 ha, largest patch, area-weighted mean patch size
  habitat_patch_sizes.csv patch sizes (for size-distribution plots)
  habitat_or_years.csv    Oregon 2012-2022: area and share >= each threshold per NAIP year (same hectares; MTBS
                          fire up to that year excluded)
  habitat_*.png           figures (R: consequences_habitat.R)
"""
import argparse
import os

import numpy as np
import pandas as pd

D = "/scratch/rxv7nr/naip_pc/_analysis/consequences"
OUT = os.path.join(D, "habitat")
INK, MUTED, GRID, SURF = "#1f1f1d", "#6b6b66", "#e4e3df", "#fcfcfb"
BLUES = ["#c7dcf3", "#6fa3e3", "#2a78d6", "#0b3d7a"]
ST_COL = {"OR": "#2a78d6", "CO": "#e07b28"}


def load(st):
    with np.load(os.path.join(D, f"frame_{st}.npz")) as z:
        f = {k: z[k] for k in z.files}
    y = int(f["year"])
    before = (np.uint64(1) << np.uint64(y - 1984 + 1)) - np.uint64(1)
    keep = ((f["fire_bits_buf"] & before) == 0) & (np.nan_to_num(f["lcms_fire_all"]) < 0.05) \
        & (f["acq_doy"] >= 121) & (f["acq_doy"] <= 243)
    return f, keep, y


def patches(f, keep, thr):
    from scipy import ndimage
    r, c = f["row"][keep], f["col"][keep]
    hi = f["n_trees"][keep] >= thr
    r0, c0 = r.min(), c.min()
    grid = np.zeros((r.max() - r0 + 1, c.max() - c0 + 1), bool)
    grid[r[hi] - r0, c[hi] - c0] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3), int))
    sizes = np.bincount(lab.ravel())[1:]
    return sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", default="OR,CO")
    ap.add_argument("--thresholds", default="5,10,25,50")
    a = ap.parse_args()
    thr = [int(t) for t in a.thresholds.split(",")]
    os.makedirs(OUT, exist_ok=True)
    dens, pat, sizes_rows, yrs = [], [], [], []
    for st in a.states.split(","):
        f, keep, y = load(st)
        n = f["n_trees"][keep]
        rec = dict(state=st, year=y, hectares=int(keep.sum()), mean=float(n.mean()),
                   **{f"p{q}": float(np.percentile(n, q)) for q in (50, 75, 90, 95, 99)})
        for t in thr:
            rec[f"ha_ge{t}"] = int((n >= t).sum())
            rec[f"share_ge{t}"] = float((n >= t).mean())
        dens.append(rec)
        for t in thr:
            s = patches(f, keep, t)
            pat.append(dict(state=st, threshold=t, patches=len(s), area_ha=int(s.sum()),
                            area_in_ge10=int(s[s >= 10].sum()), area_in_ge100=int(s[s >= 100].sum()),
                            area_in_ge1000=int(s[s >= 1000].sum()), largest=int(s.max()) if len(s) else 0,
                            awm_patch_ha=float((s ** 2).sum() / s.sum()) if len(s) else 0))
            sizes_rows.append(pd.DataFrame(dict(state=st, threshold=t, size_ha=s)))
        if st == "OR":
            for yy in (2012, 2014, 2016, 2020, 2022):
                before = (np.uint64(1) << np.uint64(yy - 1984 + 1)) - np.uint64(1)
                k = np.isfinite(f[f"n_{yy}"]) & ((f["fire_bits_buf"] & before) == 0)
                ny = f[f"n_{yy}"][k]
                yrs.append(dict(state=st, year=yy, hectares=int(k.sum()),
                                **{f"ha_ge{t}": int((ny >= t).sum()) for t in thr},
                                **{f"share_ge{t}": float((ny >= t).mean()) for t in thr}))
    dens, pat = pd.DataFrame(dens), pd.DataFrame(pat)
    sizes = pd.concat(sizes_rows, ignore_index=True)
    dens.to_csv(os.path.join(OUT, "habitat_density.csv"), index=False, float_format="%.5g")
    pat.to_csv(os.path.join(OUT, "habitat_patches.csv"), index=False, float_format="%.5g")
    sizes.to_csv(os.path.join(OUT, "habitat_patch_sizes.csv"), index=False)
    pd.set_option("display.width", 220)
    print(dens.round(3).T.to_string())
    print(pat.to_string(index=False))
    if yrs:
        yrs = pd.DataFrame(yrs)
        yrs.to_csv(os.path.join(OUT, "habitat_or_years.csv"), index=False, float_format="%.5g")
        print(yrs.round(4).to_string(index=False))
    plot(dens, pat, sizes, yrs if len(yrs) else None, thr)


def plot(dens, pat, sizes, yrs, thr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK})
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=SURF)
    ax = axs[0]
    xs, w = np.arange(len(thr)), 0.38
    for i, (_, r) in enumerate(dens.iterrows()):
        v = [r[f"share_ge{t}"] * 100 for t in thr]
        b = ax.bar(xs + (i - 0.5) * w, v, width=w - 0.03, color=ST_COL[r.state], label=f"{r.state} {r.year}")
        for bb, vv in zip(b, v):
            ax.text(bb.get_x() + bb.get_width() / 2, vv + 0.5, f"{vv:.1f}%", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"≥ {t}" for t in thr])
    ax.set_xlabel("Snags (NAIP dead trees) per hectare"); ax.set_ylabel("Share of forest hectares (%)")
    ax.set_title("Forest area above snag-density thresholds", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    ax = axs[1]
    for st, ls in (("OR", "-"), ("CO", "--")):
        for t, c in zip(thr, BLUES):
            s = np.sort(sizes[(sizes.state == st) & (sizes.threshold == t)].size_ha.to_numpy())[::-1]
            if len(s):
                area_ccdf = np.cumsum(s) / s.sum()
                ax.plot(s, area_ccdf, color=c, ls=ls, lw=1.8, label=f"{st} ≥ {t}")
    ax.set_xscale("log")
    ax.set_xlabel("Patch size (ha, contiguous hectares above the threshold)")
    ax.set_ylabel("Share of above-threshold area in patches ≥ this size")
    ax.set_title("Snag patches: how much area is in large patches", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    ax = axs[2]
    if yrs is not None:
        for t, c in zip(thr, BLUES):
            ax.plot(yrs.year, yrs[f"share_ge{t}"] * 100, color=c, lw=2.2, marker="o", ms=6, mec=SURF, mew=1.5,
                    label=f"≥ {t} snags/ha")
        ax.set_xticks(yrs.year)
        ax.set_yscale("log")
        ax.set_ylabel("Share of hectares (%, log scale)")
        ax.set_xlabel("NAIP year")
        ax.legend(frameon=False, fontsize=8)
    ax.set_title("Oregon: snag-rich area over time", loc="left", fontsize=11, fontweight="bold")
    for ax in axs:
        ax.set_facecolor(SURF); ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Topic 5 – snag habitat from NAIP dead-tree maps (fire-excluded, May–Aug imagery)", x=0.01,
                 ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, "habitat_summary.png"), dpi=180, facecolor=SURF)
    print("wrote", os.path.join(OUT, "habitat_summary.png"))


if __name__ == "__main__":
    main()
