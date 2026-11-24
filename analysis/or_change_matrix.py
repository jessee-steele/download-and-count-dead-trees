#!/usr/bin/env python3
"""
One-off analysis: per-hectare change in dead trees vs change in date-matched NIRv between two
Oregon NAIP years, on the common hectares of or_timeseries_stack.py.

Classes (b = later year, a = earlier year):
  dead trees  increase  n_b - n_a >  +--tree_margin   (default 5)
              stable    |n_b - n_a| <= --tree_margin
              decrease  n_b - n_a <  --tree_margin
  NIRv        increase / no change / decrease with --nirv_margin (absolute NIRv units; default
              0.02 ~ the 68th percentile of |change| on undisturbed hectares, 0.021-0.027)
Hectares without a matched NIRv in either year (OR 2012 Landsat 7 SLC-off gaps) are left out
and counted.

Also prints the NIRv noise: change in matched NIRv on 'undisturbed' hectares (0 dead trees in
both years), the basis for choosing --nirv_margin. Prints matrices for each --nirv_margin given.
Run through sbatch (or_change_matrix.sbatch).
"""
import argparse

import numpy as np

STACK = "/scratch/rxv7nr/naip_pc/_analysis/or_timeseries/or_stack_2012_2014_2016_2020_2022.tif"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="2012-2022")
    ap.add_argument("--tree_margin", type=float, default=5)
    ap.add_argument("--nirv_margin", default="0.02", help="comma list; a matrix per value")
    ap.add_argument("--noise_pairs", default="2012-2022,2012-2014,2014-2016,2016-2020,2020-2022")
    a = ap.parse_args()

    import rasterio
    s = rasterio.open(STACK)
    d = list(s.descriptions)
    cache = {}

    def r(b):
        if b not in cache:
            cache[b] = s.read(d.index(b) + 1)
        return cache[b]

    print("NIRv noise: change in matched NIRv on hectares with 0 dead trees in both years")
    for p in a.noise_pairs.split(","):
        y0, y1 = map(int, p.split("-"))
        dv = r(f"nirv_matched_{y1}") - r(f"nirv_matched_{y0}")
        und = np.isfinite(dv) & (r(f"n_trees_{y0}") == 0) & (r(f"n_trees_{y1}") == 0)
        x = dv[und]
        ax_ = np.abs(x)
        q = np.percentile(ax_, [50, 68, 75, 90])
        print(f"  {y0}->{y1}: {und.sum():,} ha; median change {np.median(x):+.4f}; |change| p50 {q[0]:.4f} "
              f"p68 {q[1]:.4f} p75 {q[2]:.4f} p90 {q[3]:.4f}; share within +-0.01 {np.mean(ax_ <= 0.01):.2f}, "
              f"+-0.02 {np.mean(ax_ <= 0.02):.2f}", flush=True)

    for p in a.pairs.split(","):
        y0, y1 = map(int, p.split("-"))
        dn = r(f"n_trees_{y1}") - r(f"n_trees_{y0}")
        dv = r(f"nirv_matched_{y1}") - r(f"nirv_matched_{y0}")
        has = np.isfinite(dn)
        ok = has & np.isfinite(dv)
        tm = a.tree_margin
        tcls = {"increase": dn > tm, "stable": np.abs(dn) <= tm, "decrease": dn < -tm}
        print(f"\n{y0} -> {y1}: {ok.sum():,} hectares ({(has & ~ok).sum():,} without matched NIRv in a year left out); "
              f"dead trees stable = within +-{tm:g}", flush=True)
        for m in [float(x) for x in a.nirv_margin.split(",")]:
            vcls = {"increase": dv > m, "no change": np.abs(dv) <= m, "decrease": dv < -m}
            print(f"\n  NIRv no change = within +-{m:g}")
            hdr = "  " + "dead trees / NIRv".ljust(20) + "".join(f"{c:>22}" for c in vcls) + f"{'total':>22}"
            print(hdr)
            for tn, tmask in tcls.items():
                cells = [int((ok & tmask & vm).sum()) for vm in vcls.values()]
                tot = sum(cells)
                print(f"  {tn:<20}" + "".join(f"{c:>13,} ({c / ok.sum():5.1%})" for c in cells) + f"{tot:>13,} ({tot / ok.sum():5.1%})")
            cols = [int((ok & vm).sum()) for vm in vcls.values()]
            print(f"  {'total':<20}" + "".join(f"{c:>13,} ({c / ok.sum():5.1%})" for c in cols))
            # row percentages: of hectares in each dead-tree class, share in each NIRv class
            print("  row %: " + "; ".join(
                f"{tn}: " + "/".join(f"{(ok & tmask & vm).sum() / max((ok & tmask).sum(), 1):.0%}" for vm in vcls.values())
                for tn, tmask in tcls.items()) + "  (NIRv increase/no change/decrease)", flush=True)
        for tn, tmask in tcls.items():
            x = dv[ok & tmask]
            print(f"  {tn}: median NIRv change {np.median(x):+.4f}; median dead-tree change {np.median(dn[ok & tmask]):+.0f}", flush=True)


if __name__ == "__main__":
    main()
