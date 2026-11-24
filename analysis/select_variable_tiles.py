#!/usr/bin/env python3
"""
One-off: find one Oregon location (a NAIP quarter-quad, the fixed tile footprint) whose
hectares have very high interannual variability in detected dead trees, and copy that
quarter-quad's tile for each year plus its clipped md1 detection points for review.

Per hectare (common hectares of or_timeseries_stack.py, all years 2012/14/16/20/22):
  swing = sum_t |n_{t+1} - n_t| - |n_2022 - n_2012|
the back-and-forth movement that is not explained by the net change (a hectare that goes
0 -> 80 -> 0 scores 160; a steady 0 -> 20 -> 40 -> 60 -> 80 scores 0). A hectare is "highly
variable" when swing >= --min_swing (default 100). Quarter-quads (footprint from the 2022
tiles) are ranked by the number of highly variable hectares; the top one present in every
year is copied. Ties / alternatives are printed.

Output (--out): <year>_<system_index>.tif, <year>_<system_index>_points.gpkg,
hectares.gpkg (100 m cells of the chosen quarter-quad with n_trees per year, swing,
max-min, nirv_matched per year), ranking.csv (top quarter-quads).
Run through sbatch (select_variable_tiles.sbatch).
"""
import argparse
import glob
import os
import shutil

import numpy as np
import pandas as pd

ROOT = "/scratch/rxv7nr/naip_pc"
STACK = os.path.join(ROOT, "_analysis", "or_timeseries", "or_stack_2012_2014_2016_2020_2022.tif")
YEARS = [2012, 2014, 2016, 2020, 2022]


def qq(name):
    return "_".join(os.path.basename(name).split("_")[:3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min_swing", type=float, default=100)
    ap.add_argument("--rank", type=int, default=1, help="Which quarter-quad of the ranking to copy (1 = top)")
    ap.add_argument("--out", default=os.path.join(ROOT, "_review", "high_interannual_variability"))
    a = ap.parse_args()

    import geopandas as gpd
    import rasterio
    from rasterio.warp import transform_bounds
    from shapely.geometry import box

    s = rasterio.open(STACK)
    d = list(s.descriptions)
    r = lambda b: s.read(d.index(b) + 1)
    n = np.stack([r(f"n_trees_{y}") for y in YEARS])
    ok = np.all(np.isfinite(n), axis=0)
    steps = np.abs(np.diff(n, axis=0)).sum(axis=0)
    swing = np.where(ok, steps - np.abs(n[-1] - n[0]), np.nan)
    rows, cols = np.nonzero(ok & (swing >= a.min_swing))
    print(f"common hectares {ok.sum():,}; swing >= {a.min_swing:g}: {rows.size:,} "
          f"({rows.size / ok.sum():.3%}); swing p50/p90/p99 {np.nanpercentile(swing, [50, 90, 99]).round(1)}", flush=True)
    xs, ys = s.transform * (cols + 0.5, rows + 0.5)

    # quarter-quad footprints from the 2022 tiles (EPSG:5070 bounds)
    fp = []
    for f in sorted(glob.glob(os.path.join(ROOT, "OR_2022", "tiles", "*.tif"))):
        if f.endswith(".part.tif"):
            continue
        with rasterio.open(f) as t:
            fp.append((qq(f), *transform_bounds(t.crs, "EPSG:5070", *t.bounds, densify_pts=21)))
    fp = pd.DataFrame(fp, columns=["qq", "l", "b", "r", "t"])
    lab = np.array([""] * rows.size, dtype=object)
    for row in fp.itertuples():
        m = (lab == "") & (xs >= row.l) & (xs < row.r) & (ys >= row.b) & (ys < row.t)
        lab[m] = row.qq
    hv = pd.DataFrame(dict(qq=lab, swing=swing[rows, cols]))
    hv = hv[hv.qq != ""]
    # tiles per year for each quarter-quad
    tiles = {y: {qq(f): f for f in glob.glob(os.path.join(ROOT, f"OR_{y}", "tiles", "*.tif")) if not f.endswith(".part.tif")}
             for y in YEARS}
    rank = hv.groupby("qq").agg(n_variable_ha=("swing", "size"), swing_mean=("swing", "mean"),
                                swing_max=("swing", "max")).sort_values("n_variable_ha", ascending=False)
    rank["in_all_years"] = [all(q in tiles[y] for y in YEARS) for q in rank.index]
    rank = rank[rank.in_all_years]
    os.makedirs(a.out, exist_ok=True)
    rank.head(25).to_csv(os.path.join(a.out, "ranking.csv"))
    print(rank.head(10).round(1).to_string(), flush=True)

    q = rank.index[a.rank - 1]
    row = fp[fp.qq == q].iloc[0]
    print(f"\nchosen quarter-quad {q} (rank {a.rank}): {int(rank.loc[q, 'n_variable_ha'])} hectares with swing >= "
          f"{a.min_swing:g}", flush=True)
    for y in YEARS:
        src = tiles[y][q]
        si = os.path.basename(src)[:-4]
        shutil.copy2(src, os.path.join(a.out, f"{y}_{si}.tif"))
        pts = os.path.join(ROOT, f"OR_{y}", "inference", "points_clipped", f"{si}.gpkg")
        if os.path.exists(pts):
            shutil.copy2(pts, os.path.join(a.out, f"{y}_{si}_points.gpkg"))
        else:
            print(f"  no points file for {si}", flush=True)
        print(f"  {y}: {si}", flush=True)

    # hectare cells of the chosen quarter-quad with their per-year values
    c0, r0 = ~s.transform * (row.l, row.t)
    c1, r1 = ~s.transform * (row.r, row.b)
    rr, cc = np.mgrid[int(np.floor(r0)):int(np.ceil(r1)), int(np.floor(c0)):int(np.ceil(c1))]
    rr, cc = rr.ravel(), cc.ravel()
    keep = (rr >= 0) & (cc >= 0) & (rr < s.height) & (cc < s.width)
    rr, cc = rr[keep], cc[keep]
    cx, cy = s.transform * (cc + 0.5, rr + 0.5)
    inq = (cx >= row.l) & (cx < row.r) & (cy >= row.b) & (cy < row.t) & ok[rr, cc]
    rr, cc, cx, cy = rr[inq], cc[inq], cx[inq], cy[inq]
    rec = {"swing": swing[rr, cc], "range": (n.max(axis=0) - n.min(axis=0))[rr, cc]}
    for i, y in enumerate(YEARS):
        rec[f"n_{y}"] = n[i][rr, cc]
    for y in YEARS:
        rec[f"nirv_{y}"] = r(f"nirv_matched_{y}")[rr, cc]
    rec["variable"] = rec["swing"] >= a.min_swing
    g = gpd.GeoDataFrame(rec, geometry=[box(x - 50, y - 50, x + 50, y + 50) for x, y in zip(cx, cy)], crs="EPSG:5070")
    g.to_file(os.path.join(a.out, "hectares.gpkg"))
    print(f"\nhectares in {q}: {len(g):,}; variable (swing >= {a.min_swing:g}) {int(g.variable.sum())}", flush=True)
    print("mean dead trees per hectare by year (all hectares of the quarter-quad): " +
          ", ".join(f"{y} {g[f'n_{y}'].mean():.1f}" for y in YEARS), flush=True)
    print("among the variable hectares: " + ", ".join(f"{y} {g.loc[g.variable, f'n_{y}'].mean():.1f}" for y in YEARS), flush=True)
    print(g.sort_values("swing", ascending=False).head(8)[["swing"] + [f"n_{y}" for y in YEARS]].round(0).to_string(), flush=True)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
