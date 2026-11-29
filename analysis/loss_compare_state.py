#!/usr/bin/env python3
"""
Per-state extraction for the multi-state Landsat forest-loss comparison (combined by
loss_compare_west.py). Works on the merged multi-state map, so every state is processed the same way:

  mortality  _merged/hectares_merged_md1_clipped_watermasked_forest1985.tif   (water + 1985-forest mask)
  greenness  _merged/landsat_vi_merged_clipped.tif                            nirv_summer, savi_summer
  loss       _analysis/loss_compare/loss_products_merged_<ST>_<YEAR>[_lc].tif  (loss_products_fetch.py --merged)
  state      _analysis/loss_compare/merged_state_id.tif                       (make_state_id_raster.py)

Cells used: inside the state (cell centre), fully imaged (covered_frac >= 0.99), loss data present.
Year Y = the state's NAIP year in the merged map; loss windows w5 = Y-5..Y, w10 = Y-10..Y (main),
all = product start..Y. A hectare is flagged by a product when its loss covers >= --flag_frac (0.05).
Products: hansen (Hansen GFC v1.13), lcms (LCMS v2025-11 any vegetation loss), stress (LCMS insect/
disease/drought, classes 10-12), either (hansen or lcms).

Outputs in _analysis/loss_compare/west/:
  <ST>_by_trees.csv     share flagged per dead-tree bin x product x window (all used hectares)
  <ST>_mortality.npz    one entry per mortality hectare (n_trees >= --min_trees, default 25):
                        row, col (merged grid), n_trees, conf50_share, nirv_summer, savi_summer,
                        lc (dominant LCMS land cover code, see LC_NAMES), treecover2000, slowprob_w5,
                        flags (uint16 bit field: bit = PRODUCTS.index(p) * 3 + WINDOWS.index(w)),
                        acq_doy (NAIP flight day of year of the hectare, merged map)
  <ST>_by_trees.csv has a column season: "all" (every used hectare) and "may_aug" (only hectares flown
  May 1 - Aug 31, day of year 121-243; NAIP years 2021-2023 are not leap years)
Run through sbatch (loss_compare_state.sbatch --state ST).
"""
import argparse
import os

import numpy as np

ROOT = "/scratch/rxv7nr/naip_pc"
LC_DIR = os.path.join(ROOT, "_analysis", "loss_compare")
OUT = os.path.join(LC_DIR, "west")
MORT = os.path.join(ROOT, "_merged", "hectares_merged_md1_clipped_watermasked_forest1985.tif")
VI = os.path.join(ROOT, "_merged", "landsat_vi_merged_clipped.tif")
PRODUCTS = ["hansen", "lcms", "stress", "either"]
WINDOWS = ["w5", "w10", "all"]
BINS = [(0, 0), (1, 4), (5, 9), (10, 24), (25, 49), (50, 99), (100, np.inf)]
LC_NAMES = {1: "Trees", 2: "Shrubs & trees", 3: "Grass & trees", 4: "Barren & trees", 5: "Shrub / grass",
            6: "Barren", 7: "Water / snow", 0: "Mixed (< 50% one class)"}
SEASON = (121, 243)      # May 1 - Aug 31 (day of year, non-leap years)
LC_BANDS = ["lc_trees", "lc_shrub_trees", "lc_grass_trees", "lc_barren_trees", "lc_shrub_grass", "lc_barren", "lc_other"]


def lab(b):
    lo, hi = b
    return "0" if hi == 0 else (f"≥{lo}" if not np.isfinite(hi) else f"{lo}–{hi}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--flag_frac", type=float, default=0.05)
    ap.add_argument("--min_trees", type=float, default=25)
    a = ap.parse_args()
    import pandas as pd
    import rasterio
    from rasterio.windows import from_bounds
    st = a.state.upper()
    sid = pd.read_csv(os.path.join(LC_DIR, "merged_state_id.csv"))
    row = sid[sid.state == st].iloc[0]
    y = int(row.year)
    tag = f"merged_{st}_{y}"
    lp = rasterio.open(os.path.join(LC_DIR, f"loss_products_{tag}.tif"))
    lcf = rasterio.open(os.path.join(LC_DIR, f"loss_products_{tag}_lc.tif"))
    m = rasterio.open(MORT)
    vi = rasterio.open(VI)
    ids = rasterio.open(os.path.join(LC_DIR, "merged_state_id.tif"))
    win = from_bounds(*lp.bounds, transform=m.transform).round_offsets().round_lengths()
    assert lcf.transform == lp.transform and vi.transform == m.transform == ids.transform
    rd = lambda s, b, w=None: s.read(list(s.descriptions).index(b) + 1, window=w)
    n = rd(m, "n_trees", win)
    use = (np.isfinite(n) & (rd(m, "covered_frac", win) >= 0.99) & (ids.read(1, window=win) == row.id)
           & np.isfinite(rd(lp, "lcms_loss_w10")))
    R, C = np.nonzero(use)
    n = n[use]
    doy = rd(m, "acq_doy", win)[use]
    seasons = {"all": np.ones(n.size, bool), "may_aug": (doy >= SEASON[0]) & (doy <= SEASON[1])}
    v = {b: rd(lp, b)[use] for b in lp.descriptions}
    fl = {}
    for w in WINDOWS:
        h, l = v[f"hansen_loss_{w}"] >= a.flag_frac, v[f"lcms_loss_{w}"] >= a.flag_frac
        fl[("hansen", w)], fl[("lcms", w)] = h, l
        fl[("stress", w)] = v[f"lcms_stress_{w}"] >= a.flag_frac
        fl[("either", w)] = h | l
    print(f"{st} {y}: {use.sum():,} fully imaged hectares in the state (merged map, water + 1985-forest masked)", flush=True)

    os.makedirs(OUT, exist_ok=True)
    rows = []
    for sn, sm in seasons.items():
        for b in BINS:
            mb = (n >= b[0]) & (n <= b[1]) & sm
            for (p, w), f in fl.items():
                rows.append(dict(state=st, year=y, season=sn, trees=lab(b), product=p, window=w, hectares=int(mb.sum()),
                                 flagged=int((f & mb).sum())))
    bt = pd.DataFrame(rows)
    bt["share_flagged"] = bt.flagged / bt.hectares.where(bt.hectares > 0)
    bt.to_csv(os.path.join(OUT, f"{st}_by_trees.csv"), index=False, float_format="%.5g")
    print(f"flown May 1 - Aug 31: {seasons['may_aug'].mean():.1%} of hectares")
    print(bt[(bt["product"] == "either") & (bt.season == "all")].pivot_table(index="window", columns="trees", values="share_flagged", sort=False)
          [[lab(b) for b in BINS]].round(3).to_string(), flush=True)

    mort = n >= a.min_trees
    lcs = np.stack([rd(lcf, k)[use][mort] for k in LC_BANDS])
    dom = np.nanargmax(np.nan_to_num(lcs, nan=-1), axis=0) + 1
    dom[np.nanmax(np.nan_to_num(lcs, nan=-1), axis=0) < 0.5] = 0
    flags = np.zeros(mort.sum(), np.uint16)
    for i, p in enumerate(PRODUCTS):
        for j, w in enumerate(WINDOWS):
            flags |= (fl[(p, w)][mort].astype(np.uint16) << (i * 3 + j))
    with np.errstate(invalid="ignore", divide="ignore"):
        conf50 = rd(m, "n_trees_conf50", win)[use][mort] / n[mort]
    np.savez_compressed(os.path.join(OUT, f"{st}_mortality.npz"), state=st, year=y,
                        row=(R[mort] + win.row_off).astype(np.int32), col=(C[mort] + win.col_off).astype(np.int32),
                        n_trees=n[mort].astype(np.float32), conf50_share=conf50.astype(np.float32),
                        nirv_summer=rd(vi, "nirv_summer", win)[use][mort].astype(np.float32),
                        savi_summer=rd(vi, "savi_summer", win)[use][mort].astype(np.float32),
                        lc=dom.astype(np.uint8), treecover2000=v["hansen_treecover2000"][mort].astype(np.float32),
                        slowprob_w5=v["lcms_slowprob_max_w5"][mort].astype(np.float32), flags=flags,
                        acq_doy=doy[mort].astype(np.float32))
    print(f"mortality hectares (n_trees >= {a.min_trees:g}): {mort.sum():,}; missed by both products: "
          + ", ".join(f"{w} {np.mean(~fl[('either', w)][mort]):.1%}" for w in WINDOWS), flush=True)
    print(f"wrote {OUT}/{st}_by_trees.csv, {st}_mortality.npz", flush=True)


if __name__ == "__main__":
    main()
