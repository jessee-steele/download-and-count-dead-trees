#!/usr/bin/env python3
"""
One-off: pick NAIP tiles with high-mortality hectares whose peak-summer NIRv is higher than
expected, and copy them (plus their clipped md1 detection points) to a review folder.

Uses the table from mortality_vs_nirv.py (hectares with >= 50 dead trees). A hectare is
flagged in a state when
  n_trees >= --min_trees (default 200), and
  nirv_summer >= the state's --pct (default 90th) percentile of nirv_summer among hectares in
  the same 10-tree bin (i.e. greener than 90% of hectares with a similar dead-tree count).
Each flagged hectare is assigned to the tile of that state's mapped year whose footprint
contains the hectare centre; per state the --per_state tiles with the most flagged hectares
are copied.

Output (--out): <ST>/<system_index>.tif (NAIP 1 m tile), <ST>/<system_index>_points.gpkg
(clipped md1 detections), flagged_hectares.gpkg (100 m cells of all flagged hectares, with
the tile they fall in), selected_tiles.csv. Run through sbatch (select_review_tiles.sbatch).
"""
import argparse
import glob
import os
import shutil

import numpy as np
import pandas as pd

ROOT = "/scratch/rxv7nr/naip_pc"
TABLE = os.path.join(ROOT, "_analysis", "mortality_vs_nirv_ge50.csv.gz")
YEARS = {"UT": 2021, "CO": 2021, "OR": 2022, "CA": 2022, "ID": 2023}   # years in the merged map


def footprints(st, yr):
    import rasterio
    from rasterio.warp import transform_bounds
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, f"{st}_{yr}", "tiles", "*.tif"))):
        if f.endswith(".part.tif"):
            continue
        with rasterio.open(f) as s:
            l, b, r, t = transform_bounds(s.crs, "EPSG:5070", *s.bounds, densify_pts=21)
        rows.append(dict(system_index=os.path.basename(f)[:-4], l=l, b=b, r=r, t=t, path=f))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", default="UT,CO,OR,CA,ID")
    ap.add_argument("--min_trees", type=float, default=200)
    ap.add_argument("--pct", type=float, default=90)
    ap.add_argument("--per_state", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "_review", "high_mortality_high_nirv"))
    a = ap.parse_args()

    import geopandas as gpd
    from shapely.geometry import box

    df = pd.read_csv(TABLE)
    os.makedirs(a.out, exist_ok=True)
    flagged_all, chosen = [], []
    for st in a.states.split(","):
        yr = YEARS[st]
        d = df[df["state"] == st].copy()
        d["bin"] = (d["n_trees"] // 10).astype(int)
        thr = d.groupby("bin")["nirv_summer"].quantile(a.pct / 100)
        med = d.groupby("bin")["nirv_summer"].median()
        d["nirv_bin_p"] = d["bin"].map(thr)
        d["nirv_bin_median"] = d["bin"].map(med)
        f = d[(d["n_trees"] >= a.min_trees) & (d["nirv_summer"] >= d["nirv_bin_p"])].copy()
        fp = footprints(st, yr)
        # assign each flagged hectare to the tile containing its centre (first match; QQ footprints barely overlap)
        tile = np.array([""] * len(f), dtype=object)
        xs, ys = f["x"].to_numpy(), f["y"].to_numpy()
        for row in fp.itertuples():
            m = (tile == "") & (xs >= row.l) & (xs < row.r) & (ys >= row.b) & (ys < row.t)
            tile[m] = row.system_index
        f["system_index"] = tile
        f["year"] = yr
        n_tile = f[f["system_index"] != ""].groupby("system_index").agg(
            n_flagged=("n_trees", "size"), n_trees_mean=("n_trees", "mean"), nirv_mean=("nirv_summer", "mean"),
            nirv_bin_median_mean=("nirv_bin_median", "mean"), conf_mean=("conf_mean", "mean"),
            forest_frac=("forest_frac", "mean")).sort_values("n_flagged", ascending=False)
        print(f"{st} {yr}: {len(d):,} ha >= 50 trees; flagged {len(f):,} (>= {a.min_trees:g} trees and NIRv >= bin "
              f"p{a.pct:g}); in {len(n_tile)} tiles; unassigned {int((f['system_index'] == '').sum())}", flush=True)
        print(n_tile.head(5).round(3).to_string(), flush=True)
        os.makedirs(os.path.join(a.out, st), exist_ok=True)
        for si, r in n_tile.head(a.per_state).iterrows():
            src = fp.loc[fp.system_index == si, "path"].iloc[0]
            shutil.copy2(src, os.path.join(a.out, st, f"{si}.tif"))
            pts = os.path.join(ROOT, f"{st}_{yr}", "inference", "points_clipped", f"{si}.gpkg")
            if os.path.exists(pts):
                shutil.copy2(pts, os.path.join(a.out, st, f"{si}_points.gpkg"))
            chosen.append(dict(state=st, year=yr, system_index=si, **r.round(4).to_dict()))
        flagged_all.append(f)
    fl = pd.concat(flagged_all, ignore_index=True)
    g = gpd.GeoDataFrame(fl.drop(columns=["bin"]), geometry=[box(x - 50, y - 50, x + 50, y + 50) for x, y in zip(fl.x, fl.y)],
                         crs="EPSG:5070")
    g["selected_tile"] = g["system_index"].isin([c["system_index"] for c in chosen])
    g.to_file(os.path.join(a.out, "flagged_hectares.gpkg"))
    pd.DataFrame(chosen).to_csv(os.path.join(a.out, "selected_tiles.csv"), index=False)
    print(pd.DataFrame(chosen).to_string(), flush=True)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
