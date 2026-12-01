#!/usr/bin/env python3
"""
One-off analysis: sister of or_stable_nirv_by_level.py (pooled version). Oregon hectares split by NIRv change
2012 -> 2022 into three classes, and within each the dead-tree trajectories by dead-tree change:
  NIRv class   Stable NIRv (|change| <= --nirv_margin), Decreased NIRv (< -margin), Increased NIRv (> +margin)
  dead trees   All, increased (> +--tree_margin), stable (+-margin), decreased (< -margin), change y0 -> y1
Defaults match the current figure: summer NIRv (step 12: median of clear Landsat observations 1 Jul - 31 Aug of
each NAIP year), hectares with NLCD 1985 forest >= 0.5, margins 0.02 NIRv and 5 dead trees.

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--y0", type=int, default=2012)
    ap.add_argument("--y1", type=int, default=2022)
    ap.add_argument("--nirv_margin", type=float, default=0.02)
    ap.add_argument("--tree_margin", type=float, default=5)
    ap.add_argument("--forest_min", type=float, default=0.5)
    ap.add_argument("--nirv_band", choices=["matched", "summer"], default="summer")
    a = ap.parse_args()
    import pandas as pd
    import rasterio
    from rasterio.windows import from_bounds
    tag = ("_forest1985" if a.forest_min > 0 else "") + ("_summer" if a.nirv_band == "summer" else "")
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
    vm, tm = a.nirv_margin, a.tree_margin
    dvo = dv[ok]
    n = {y: r(f"n_trees_{y}")[ok].astype(np.float64) for y in L.YEARS}
    dn = n[a.y1] - n[a.y0]
    classes = {"Stable NIRv": np.abs(dvo) <= vm, "Decreased NIRv": dvo < -vm, "Increased NIRv": dvo > vm}
    groups = {"All hectares": np.ones(dn.size, bool),
              f"Dead trees increased (> +{tm:g})": dn > tm,
              f"Dead trees stable (±{tm:g})": np.abs(dn) <= tm,
              f"Dead trees decreased (< −{tm:g})": dn < -tm}
    rows = []
    for c, cm in classes.items():
        for g, gm in groups.items():
            m = cm & gm
            for y in L.YEARS:
                x = n[y][m]
                rows.append(dict(nirv_class=c, group=g, year=y, hectares=int(m.sum()), mean=x.mean(),
                                 std=x.std(ddof=1), median=np.median(x), p10=np.percentile(x, 10),
                                 p25=np.percentile(x, 25), p75=np.percentile(x, 75), p90=np.percentile(x, 90),
                                 nirv_band=a.nirv_band, forest_min=a.forest_min, nirv_margin=vm, tree_margin=tm))
        print(f"{c}: {int(cm.sum()):,} hectares ({cm.mean():.1%}), mean NIRv change {dvo[cm].mean():+.4f}", flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(L.D, f"or_nirv_change_classes{tag}.csv")
    df.to_csv(out, index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print(df[["nirv_class", "group", "year", "hectares", "mean", "median"]].round(2).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
