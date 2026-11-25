#!/usr/bin/env python3
"""
One-off: find one Oregon location (a NAIP quarter-quad) where dead trees increased steadily
from 2012 to 2022 while the date-matched Landsat NIRv stayed near constant, and copy that
quarter-quad's tile for each year plus its clipped md1 detection points for review.
Companion of select_variable_tiles.py (which picks the opposite: strong back-and-forth swings).

Per hectare (common hectares of or_timeseries_stack.py, years 2012/14/16/20/22):
  dn    = n_2022 - n_2012
  dnirv = nirv_matched_2022 - nirv_matched_2012
  swing = sum_t |n_{t+1} - n_t| - |dn|        (0 for a monotonic series)
A hectare qualifies when dn >= --min_increase (20), |dnirv| <= --nirv_margin (0.02, the
"stable NIRv" margin of or_change_matrix.py), swing <= --max_swing_frac * dn (0.5) and its
largest single-interval rise <= --max_step_frac * dn (0.6; gradual, not a one-year jump).
Quarter-quads (2022 tile footprints) are ranked by qualifying hectares. For the top
candidates the quarter-quad-wide mean trajectory is computed on all its common hectares;
the chosen one is the highest ranked whose tiles exist in every year, were all flown in
June-September (avoids the leaf-off / senescence confound), and whose quarter-quad mean
trajectory is itself steady (same swing and step rules on the quarter-quad means).

Output (--out): <year>_<system_index>.tif, <year>_<system_index>_points.gpkg,
hectares.gpkg (100 m cells with n per year, dn, swing, nirv per year, dnirv, qualifies),
ranking.csv (candidates with their checks). Run through sbatch (select_increase_tiles.sbatch).
"""
import argparse
import glob
import os
import re
import shutil

import numpy as np
import pandas as pd

ROOT = "/scratch/rxv7nr/naip_pc"
STACK = os.path.join(ROOT, "_analysis", "or_timeseries", "or_stack_2012_2014_2016_2020_2022.tif")
YEARS = [2012, 2014, 2016, 2020, 2022]


def qq(name):
    return "_".join(os.path.basename(name).split("_")[:3])


def flight_month(path):
    m = re.search(r"_(\d{8})", os.path.basename(path))
    return int(m.group(1)[4:6]) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min_increase", type=float, default=20)
    ap.add_argument("--nirv_margin", type=float, default=0.02)
    ap.add_argument("--max_swing_frac", type=float, default=0.5)
    ap.add_argument("--max_step_frac", type=float, default=0.6,
                    help="Largest single-interval rise must be <= this fraction of the net increase (gradual, not one jump)")
    ap.add_argument("--n_candidates", type=int, default=40)
    ap.add_argument("--rank", type=int, default=1, help="Which passing quarter-quad to copy (1 = best)")
    ap.add_argument("--out", default=os.path.join(ROOT, "_review", "increase_stable_nirv_gradual"))
    a = ap.parse_args()

    import geopandas as gpd
    import rasterio
    from rasterio.warp import transform_bounds
    from shapely.geometry import box

    s = rasterio.open(STACK)
    d = list(s.descriptions)
    r = lambda b: s.read(d.index(b) + 1)
    n = np.stack([r(f"n_trees_{y}") for y in YEARS])
    v = np.stack([r(f"nirv_matched_{y}") for y in YEARS])
    ok = np.all(np.isfinite(n), axis=0) & np.isfinite(v[0]) & np.isfinite(v[-1])
    dn = n[-1] - n[0]
    dv = v[-1] - v[0]
    swing = np.abs(np.diff(n, axis=0)).sum(axis=0) - np.abs(dn)
    maxstep = np.diff(n, axis=0).max(axis=0)
    qual = (ok & (dn >= a.min_increase) & (np.abs(dv) <= a.nirv_margin) & (swing <= a.max_swing_frac * dn)
            & (maxstep <= a.max_step_frac * dn))
    rows, cols = np.nonzero(qual)
    print(f"common hectares {ok.sum():,}; qualifying (dn >= {a.min_increase:g}, |dNIRv| <= {a.nirv_margin:g}, "
          f"swing <= {a.max_swing_frac:g}*dn, max step <= {a.max_step_frac:g}*dn): {rows.size:,}", flush=True)
    xs, ys = s.transform * (cols + 0.5, rows + 0.5)

    fp = []
    for f in sorted(glob.glob(os.path.join(ROOT, "OR_2022", "tiles", "*.tif"))):
        if f.endswith(".part.tif"):
            continue
        with rasterio.open(f) as t:
            fp.append((qq(f), *transform_bounds(t.crs, "EPSG:5070", *t.bounds, densify_pts=21)))
    fp = pd.DataFrame(fp, columns=["qq", "l", "b", "r", "t"]).drop_duplicates("qq").set_index("qq")
    lab = np.array([""] * rows.size, dtype=object)
    for q, row in fp.iterrows():
        m = (lab == "") & (xs >= row.l) & (xs < row.r) & (ys >= row.b) & (ys < row.t)
        lab[m] = q
    hv = pd.Series(lab)
    hv = hv[hv != ""]
    tiles = {y: {qq(f): f for f in glob.glob(os.path.join(ROOT, f"OR_{y}", "tiles", "*.tif")) if not f.endswith(".part.tif")}
             for y in YEARS}

    def cells(q):
        row = fp.loc[q]
        c0, r0 = ~s.transform * (row.l, row.t)
        c1, r1 = ~s.transform * (row.r, row.b)
        rr, cc = np.mgrid[max(int(np.floor(r0)), 0):min(int(np.ceil(r1)), s.height),
                          max(int(np.floor(c0)), 0):min(int(np.ceil(c1)), s.width)]
        rr, cc = rr.ravel(), cc.ravel()
        cx, cy = s.transform * (cc + 0.5, rr + 0.5)
        k = (cx >= row.l) & (cx < row.r) & (cy >= row.b) & (cy < row.t) & ok[rr, cc]
        return rr[k], cc[k], cx[k], cy[k]

    recs = []
    for q, cnt in hv.value_counts().head(a.n_candidates).items():
        rr, cc, _, _ = cells(q)
        mu = n[:, rr, cc].mean(axis=1)
        net = mu[-1] - mu[0]
        qswing = np.abs(np.diff(mu)).sum() - abs(net)
        months = {y: flight_month(tiles[y][q]) if q in tiles[y] else None for y in YEARS}
        rec = dict(qq=q, n_qualifying_ha=int(cnt), n_common_ha=rr.size, share_qualifying=cnt / max(rr.size, 1),
                   mean_dnirv=float(np.nanmean(dv[rr, cc])),
                   **{f"mean_n_{y}": float(m_) for y, m_ in zip(YEARS, mu)},
                   qq_swing=float(qswing), qq_net=float(net),
                   in_all_years=all(months[y] is not None for y in YEARS),
                   summer_flights=all(months[y] is not None and 6 <= months[y] <= 9 for y in YEARS),
                   months="/".join(str(months[y]) for y in YEARS))
        rec["qq_max_step"] = float(np.diff(mu).max())
        rec["steady_qq_mean"] = net > 0 and qswing <= a.max_swing_frac * net and rec["qq_max_step"] <= a.max_step_frac * net
        rec["passes"] = rec["in_all_years"] and rec["summer_flights"] and rec["steady_qq_mean"]
        recs.append(rec)
    rank = pd.DataFrame(recs).set_index("qq")
    os.makedirs(a.out, exist_ok=True)
    rank.to_csv(os.path.join(a.out, "ranking.csv"), float_format="%.4g")
    pd.set_option("display.width", 250)
    print(rank.head(20).round(3).to_string(), flush=True)

    passing = rank[rank.passes]
    if len(passing) < a.rank:
        raise SystemExit(f"only {len(passing)} candidates pass all checks")
    q = passing.index[a.rank - 1]
    print(f"\nchosen quarter-quad {q}: {int(rank.loc[q, 'n_qualifying_ha'])} qualifying hectares", flush=True)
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

    rr, cc, cx, cy = cells(q)
    rec = {}
    for i, y in enumerate(YEARS):
        rec[f"n_{y}"] = n[i][rr, cc]
    rec["dn"] = dn[rr, cc]
    rec["swing"] = swing[rr, cc]
    for i, y in enumerate(YEARS):
        rec[f"nirv_{y}"] = v[i][rr, cc]
    rec["dnirv"] = dv[rr, cc]
    rec["qualifies"] = qual[rr, cc]
    g = gpd.GeoDataFrame(rec, geometry=[box(x - 50, y - 50, x + 50, y + 50) for x, y in zip(cx, cy)], crs="EPSG:5070")
    g.to_file(os.path.join(a.out, "hectares.gpkg"))
    print(f"\nhectares in {q}: {len(g):,}; qualifying {int(g.qualifies.sum())}", flush=True)
    for lab_, sub in (("all hectares", g), ("qualifying", g[g.qualifies])):
        print(f"{lab_}: mean n " + ", ".join(f"{y} {sub[f'n_{y}'].mean():.1f}" for y in YEARS) +
              "; mean nirv " + ", ".join(f"{y} {sub[f'nirv_{y}'].mean():.3f}" for y in YEARS), flush=True)
    print(g[g.qualifies].sort_values("dn", ascending=False).head(10)[[f"n_{y}" for y in YEARS] + ["swing", "dnirv"]]
          .round(3).to_string(), flush=True)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
