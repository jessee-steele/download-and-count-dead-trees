#!/usr/bin/env python3
"""
Consequences pilot: stratified sample of hectares for the Earth Engine time-series extraction
(topics 1-3: productivity, carbon, water & energy). Reads frame_<ST>.npz (consequences_frame.py).

Eligible: not fire-excluded (no MTBS perimeter within 200 m, 1984..Y; LCMS fire < 5 %), NAIP flown May 1-Aug 31.
Strata by dead trees per hectare in the NAIP year Y:
  control  0-1 (Oregon: also <= 2 in every year 2012-2022)      --n_control (default 15000; spare for matching)
  d05_24, d25_49, d50_99, d100p                                  --n_per (default 6000 each; all if fewer)
Random draw with --seed; the sample is ordered by 50 km blocks so each Earth Engine request is compact.

--design cluster (default): Earth Engine cost scales with the ~8 km processing tiles a request touches, not with
hectares, so hectares are drawn inside --n_sites sites = 8 km cells (EPSG:5070) that have >= --min_mort
eligible hectares with >= 25 dead trees and >= --min_ctrl eligible controls; sites drawn with probability
proportional to sqrt(mortality hectares); in each site up to --per_site_mort per mortality stratum and
--per_site_ctrl controls. "block" is then the site, and controls are local (same 8 km cell) by design.
Output: _analysis/consequences/sample_<ST>.csv (one row per hectare: id, stratum, row, col, x, y (EPSG:5070
cell centre), block, and every frame variable; fire_bits as integers).
"""
import argparse
import os

import numpy as np
import pandas as pd

D = "/scratch/rxv7nr/naip_pc/_analysis/consequences"
MERGED = "/scratch/rxv7nr/naip_pc/_merged/hectares_merged_md1_clipped_watermasked_forest1985.tif"
STRATA = [("d05_24", 5, 24), ("d25_49", 25, 49), ("d50_99", 50, 99), ("d100p", 100, np.inf)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--n_per", type=int, default=6000)
    ap.add_argument("--n_control", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--design", choices=["cluster", "random"], default="cluster")
    ap.add_argument("--n_sites", type=int, default=300)
    ap.add_argument("--site_km", type=float, default=8)
    ap.add_argument("--min_mort", type=int, default=20)
    ap.add_argument("--min_ctrl", type=int, default=40)
    ap.add_argument("--per_site_mort", type=int, default=20)
    ap.add_argument("--per_site_ctrl", type=int, default=40)
    a = ap.parse_args()
    import rasterio
    st = a.state.upper()
    with np.load(os.path.join(D, f"frame_{st}.npz")) as z:
        f = {k: z[k] for k in z.files}
    y = int(f["year"])
    n = f["n_trees"]
    before = (np.uint64(1) << np.uint64(y - 1984 + 1)) - np.uint64(1)
    elig = ((f["fire_bits_buf"] & before) == 0) & (np.nan_to_num(f["lcms_fire_all"]) < 0.05) \
        & (f["acq_doy"] >= 121) & (f["acq_doy"] <= 243)
    ctrl = elig & (n <= 1)
    if st == "OR":
        ctrl &= np.all([np.nan_to_num(f[f"n_{yy}"], nan=99) <= 2 for yy in (2012, 2014, 2016, 2020, 2022)], axis=0)
    rng = np.random.default_rng(a.seed)
    import rasterio
    T = rasterio.open(MERGED).transform
    if a.design == "cluster":
        xs, ys = T * (f["col"] + 0.5, f["row"] + 0.5)
        S = a.site_km * 1000
        site = (np.floor(np.asarray(xs) / S).astype(np.int64) * 100000 + np.floor(np.asarray(ys) / S).astype(np.int64))
        mort = elig & (n >= 25)
        su, inv = np.unique(site, return_inverse=True)
        nm = np.bincount(inv, weights=mort, minlength=len(su))
        nc_ = np.bincount(inv, weights=ctrl, minlength=len(su))
        cand = np.flatnonzero((nm >= a.min_mort) & (nc_ >= a.min_ctrl))
        p = np.sqrt(nm[cand]); p /= p.sum()
        chosen = rng.choice(cand, min(a.n_sites, len(cand)), replace=False, p=p)
        insite = np.isin(inv, chosen)
        print(f"sites: {len(cand)} candidate {a.site_km:g} km cells, {len(chosen)} chosen")
        picks = []
        groups = [("control", ctrl, a.per_site_ctrl)] + [(nm_, elig & (n >= lo) & (n <= hi), a.per_site_mort)
                                                          for nm_, lo, hi in STRATA]
        for name, m, k in groups:
            idx = np.flatnonzero(m & insite)
            order = rng.permutation(idx)
            sel = []
            cnt = {}
            for i in order:
                c_ = inv[i]
                if cnt.get(c_, 0) < k:
                    cnt[c_] = cnt.get(c_, 0) + 1
                    sel.append(i)
            picks.append((name, np.array(sel, dtype=np.int64)))
            print(f"{name}: eligible {m.sum():,}, in chosen sites {len(idx):,}, sampled {len(sel):,}")
    else:
        picks = None
    if picks is None:
      picks = [("control", rng.choice(np.flatnonzero(ctrl), min(a.n_control, ctrl.sum()), replace=False))]
      for name, lo, hi in STRATA:
        m = elig & (n >= lo) & (n <= hi)
        picks.append((name, rng.choice(np.flatnonzero(m), min(a.n_per, m.sum()), replace=False)))
        print(f"{name}: eligible {m.sum():,}, sampled {len(picks[-1][1]):,}")
      print(f"control: eligible {ctrl.sum():,}, sampled {len(picks[0][1]):,}")
    rows = []
    for name, idx in picks:
        df = pd.DataFrame({k: v[idx] for k, v in f.items() if isinstance(v, np.ndarray) and v.ndim == 1})
        df.insert(0, "stratum", name)
        rows.append(df)
    s = pd.concat(rows, ignore_index=True)
    s["x"], s["y"] = T * (s.col.to_numpy() + 0.5, s.row.to_numpy() + 0.5)
    bsz = a.site_km * 1000 if a.design == "cluster" else 50000
    s["block"] = (np.floor(s.x / bsz).astype(int).astype(str) + "_" + np.floor(s.y / bsz).astype(int).astype(str))
    s = s.sort_values(["block", "stratum"]).reset_index(drop=True)
    s.insert(0, "id", [f"{st}_{i:06d}" for i in range(len(s))])
    s["fire_bits"] = s.fire_bits.astype(np.uint64).astype(str)
    s["fire_bits_buf"] = s.fire_bits_buf.astype(np.uint64).astype(str)
    s["state"], s["naip_year"] = st, y
    out = os.path.join(D, f"sample_{st}.csv")
    s.to_csv(out, index=False, float_format="%.6g")
    print(f"{st}: {len(s):,} sampled hectares in {s.block.nunique()} 50 km blocks -> {out}")


if __name__ == "__main__":
    main()
