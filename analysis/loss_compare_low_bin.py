#!/usr/bin/env python3
"""
Low dead-tree bin (0-24 dead trees/ha) for the multi-state loss comparison (loss_compare_west.py), which only
keeps mortality hectares (>= 25). Same cells, rules and files as loss_compare_state.py:
  cells   inside the state, fully imaged (covered_frac >= 0.99), loss data present, water + 1985-forest masked
  flagged product loss on >= 5% of the hectare (either = Hansen GFC or LCMS any loss)
  season  "all" or "may_aug" (NAIP flown day of year 121-243)

Greenness deciles use the cut-points of loss_compare_west.py, from the mortality hectares (>= 25, from
<ST>_mortality.npz, season-filtered): scheme "west" = deciles of all states pooled; scheme "state" = deciles
within each state (the All-states rows then pool each hectare's own-state decile). Low-bin hectares outside
the range of those cut-points fall in decile 1 or 10.

Outputs (west/ for season all, west/season_may_aug/ for may_aug):
  west_deciles_low.csv     same columns as west_deciles.csv (schemes west and state, product either, trees "0–24")
  west_tree_totals.csv     hectares and total dead trees per bin (0, 1-4, 5-9, 10-24, 0-24, 25-49, 50-99, >=100),
                           share of forested hectares and of all dead trees
Run through sbatch (loss_compare_low_bin.sbatch).
"""
import glob
import os

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

ROOT = "/scratch/rxv7nr/naip_pc"
LC_DIR = os.path.join(ROOT, "_analysis", "loss_compare")
D = os.path.join(LC_DIR, "west")
MORT = os.path.join(ROOT, "_merged", "hectares_merged_md1_clipped_watermasked_forest1985.tif")
VI = os.path.join(ROOT, "_merged", "landsat_vi_merged_clipped.tif")
WINDOWS = ["w5", "w10", "all"]
SEASON = (121, 243)
INDICES = {"nirv_summer": "NIRv", "savi_summer": "SAVI"}
BINS = [("0", 0, 0), ("1–4", 1, 4), ("5–9", 5, 9), ("10–24", 10, 24), ("0–24", 0, 24),
        ("25–49", 25, 49), ("50–99", 50, 99), ("≥100", 100, np.inf)]
LOW = "0–24"


def season_mask(doy, s):
    return np.ones(doy.size, bool) if s == "all" else (doy >= SEASON[0]) & (doy <= SEASON[1])


def main():
    sid = pd.read_csv(os.path.join(LC_DIR, "merged_state_id.csv"))
    states = sorted(os.path.basename(f)[:2] for f in glob.glob(os.path.join(D, "??_mortality.npz")))
    # west cut-points from the pooled mortality hectares, per season and index
    mort = pd.concat([pd.DataFrame({k: np.load(f)[k] for k in ("n_trees", "acq_doy", *INDICES)})
                      .assign(state=os.path.basename(f)[:2])
                      for f in sorted(glob.glob(os.path.join(D, "??_mortality.npz")))], ignore_index=True)
    edges = {}
    for s in ("all", "may_aug"):
        q = mort[season_mask(mort.acq_doy.to_numpy(), s)]
        for idx in INDICES:
            x = q[idx].to_numpy(); x = x[np.isfinite(x)]
            edges[(s, idx, "west")] = np.percentile(x, np.linspace(0, 100, 11))
            for st, qs in q.groupby("state"):
                x = qs[idx].to_numpy(); x = x[np.isfinite(x)]
                edges[(s, idx, st)] = np.percentile(x, np.linspace(0, 100, 11))

    m, vi, ids = rasterio.open(MORT), rasterio.open(VI), rasterio.open(os.path.join(LC_DIR, "merged_state_id.tif"))
    rd = lambda src, b, w: src.read(list(src.descriptions).index(b) + 1, window=w)
    tot_rows, low = [], []
    for st in states:
        row = sid[sid.state == st].iloc[0]
        lp = rasterio.open(os.path.join(LC_DIR, f"loss_products_merged_{st}_{int(row.year)}.tif"))
        win = from_bounds(*lp.bounds, transform=m.transform).round_offsets().round_lengths()
        n = rd(m, "n_trees", win)
        use = (np.isfinite(n) & (rd(m, "covered_frac", win) >= 0.99) & (ids.read(1, window=win) == row.id)
               & np.isfinite(rd(lp, "lcms_loss_w10", None)))
        n = n[use].astype(np.float64)
        doy = rd(m, "acq_doy", win)[use]
        for s in ("all", "may_aug"):
            sm = season_mask(doy, s)
            for name, lo, hi in BINS:
                mb = sm & (n >= lo) & (n <= hi)
                tot_rows.append(dict(state=st, season=s, trees=name, hectares=int(mb.sum()), dead_trees=n[mb].sum()))
        lowm = n <= 24
        rec = {"state": st, "n": n[lowm], "doy": doy[lowm]}
        for w in WINDOWS:
            rec[f"f_{w}"] = ((rd(lp, f"hansen_loss_{w}", None)[use] >= 0.05)
                             | (rd(lp, f"lcms_loss_{w}", None)[use] >= 0.05))[lowm]
        for idx in INDICES:
            rec[idx] = rd(vi, idx, win)[use][lowm]
        low.append(pd.DataFrame(rec))
        print(f"{st} {int(row.year)}: {use.sum():,} hectares, {lowm.sum():,} with 0-24 dead trees", flush=True)
        del n, use, doy
    low = pd.concat(low, ignore_index=True)
    tot = pd.DataFrame(tot_rows)

    for s in ("all", "may_aug"):
        out = D if s == "all" else os.path.join(D, "season_may_aug")
        t = tot[tot.season == s].groupby("trees", sort=False)[["hectares", "dead_trees"]].sum().reset_index()
        forest = t.loc[t.trees.isin(["0–24", "25–49", "50–99", "≥100"]), "hectares"].sum()
        trees = t.loc[t.trees.isin(["0–24", "25–49", "50–99", "≥100"]), "dead_trees"].sum()
        t["pct_forest_hectares"] = 100 * t.hectares / forest
        t["pct_dead_trees"] = 100 * t.dead_trees / trees
        t.insert(0, "season", s)
        t.to_csv(os.path.join(out, "west_tree_totals.csv"), index=False, float_format="%.6g")
        print(f"\n== season {s}: {forest:,} forested hectares, {trees:,.0f} dead trees\n"
              + t.to_string(index=False, float_format=lambda x: f"{x:,.2f}"), flush=True)

        q = low[season_mask(low.doy.to_numpy(), s)]
        rows = []
        for idx, iname in INDICES.items():
            x = q[idx].to_numpy(); ok = np.isfinite(x)
            qq = q[ok].assign(v=x[ok])
            dec = {"west": np.clip(np.searchsorted(edges[(s, idx, "west")], qq.v, side="right") - 1, 0, 9) + 1,
                   "state": np.zeros(len(qq), int)}
            for st in qq.state.unique():
                m_ = (qq.state == st).to_numpy()
                dec["state"][m_] = np.clip(np.searchsorted(edges[(s, idx, st)], qq.v[m_], side="right") - 1, 0, 9) + 1
            for scheme, g in dec.items():
                for w in WINDOWS:
                    for k, gg in qq.assign(dec=g).groupby("dec"):
                        rows.append(dict(state="All states", index=iname, scheme=scheme, window=w, product="either",
                                         trees=LOW, decile=k, index_median=gg.v.median(), hectares=len(gg),
                                         share_flagged=gg[f"f_{w}"].mean()))
        dl = pd.DataFrame(rows)
        dl.to_csv(os.path.join(out, "west_deciles_low.csv"), index=False, float_format="%.5g")
        print(dl[(dl["index"] == "NIRv") & (dl.window == "w10")].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
