#!/usr/bin/env python3
"""
One-off: copy the NAIP tile (and its clipped md1 detection points) that owns each given coordinate,
for review. The state-year is the state's year in the merged map (_merged/hectares_merged_md1_sources.csv)
unless given as ST_YEAR.

The owning tile is the USGS quarter-quad containing the point (NAIP name m_<lat><lon><quad>_<ne|nw|se|sw>:
1-degree cell with its SE corner at <lat> N, <lon> W; 64 quads of 7.5' numbered from the NW corner row by row;
quarters of 3.75'), i.e. the tile whose clipped points count that location; its neighbours' collars may
also cover it. Also prints the hectare's values from the state-year map.

Usage: copy_tiles_at_points.py --out DIR ST:LON,LAT [ST_YEAR:LON,LAT ...]   (LON negative = west)
Output: <ST>_<YEAR>_<system_index>.tif, ..._points.gpkg, points_index.csv in --out.
"""
import argparse
import glob
import math
import os
import shutil

import pandas as pd

ROOT = "/scratch/rxv7nr/naip_pc"


def quarter_quad(lon, lat):
    la, lo = math.floor(lat), math.floor(-lon)               # cell 'la' N .. la+1, 'lo' W .. lo+1
    row = int((la + 1 - lat) // 0.125)
    col = int((lon - (-(lo + 1))) // 0.125)
    quad = row * 8 + col + 1
    n = lat >= la + 1 - row * 0.125 - 0.0625
    e = lon >= -(lo + 1) + col * 0.125 + 0.0625
    return f"m_{la:02d}{lo:03d}{quad:02d}_{'n' if n else 's'}{'e' if e else 'w'}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("points", nargs="+")
    a = ap.parse_args()
    import rasterio
    from rasterio.warp import transform
    src = pd.read_csv(os.path.join(ROOT, "_merged", "hectares_merged_md1_sources.csv"))
    yr = dict(zip(src.state, src.year))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for p in a.points:
        key, xy = p.split(":")
        st, y = (key.split("_") + [None])[:2]
        y = int(y) if y else int(yr[st])
        lon, lat = map(float, xy.split(","))
        qq = quarter_quad(lon, lat)
        hits = [f for f in glob.glob(os.path.join(ROOT, f"{st}_{y}", "tiles", f"{qq}_*.tif")) if not f.endswith(".part.tif")]
        rec = dict(state=st, year=y, lon=lon, lat=lat, quarter_quad=qq)
        if not hits:
            man = pd.read_csv(os.path.join(ROOT, f"{st}_{y}", "manifest.csv"))
            m = man[man.tile_id == qq]
            rec["note"] = ("tile not downloaded: " + (f"manifest note '{m.note.iloc[0]}', forest_frac {m.forest_frac.iloc[0]:.3f}"
                                                       if len(m) else "not in the manifest (no NAIP tile / not targeted)"))
            print(f"{st} {y} ({lon}, {lat}): {qq} - {rec['note']}", flush=True)
            rows.append(rec)
            continue
        f = hits[0]
        si = os.path.basename(f)[:-4]
        shutil.copy2(f, os.path.join(a.out, f"{st}_{y}_{si}.tif"))
        pts = os.path.join(ROOT, f"{st}_{y}", "inference", "points_clipped", f"{si}.gpkg")
        if os.path.exists(pts):
            shutil.copy2(pts, os.path.join(a.out, f"{st}_{y}_{si}_points.gpkg"))
        with rasterio.open(f) as t:
            xs, ys = transform("EPSG:4326", t.crs, [lon], [lat])
            inside = t.bounds.left <= xs[0] <= t.bounds.right and t.bounds.bottom <= ys[0] <= t.bounds.top
        hm = os.path.join(ROOT, f"{st}_{y}", "hectares", f"hectares_{st}_{y}.tif")
        with rasterio.open(hm) as h:
            X, Y = transform("EPSG:4326", h.crs, [lon], [lat])
            r, c = h.index(X[0], Y[0])
            d = list(h.descriptions)
            v = {b: float(h.read(d.index(b) + 1, window=((r, r + 1), (c, c + 1)))[0, 0])
                 for b in ("n_trees", "n_trees_conf50", "forest_frac", "acq_doy")}
        rec.update(system_index=si, acq_date=si.split("_")[5], point_in_tile_file=inside, points_copied=os.path.exists(pts), **v)
        rows.append(rec)
        print(f"{st} {y} ({lon}, {lat}): {si}  | hectare n_trees {v['n_trees']:.0f} (conf>=0.5 {v['n_trees_conf50']:.0f}), "
              f"NLCD 2008 forest {v['forest_frac']:.2f}, flown doy {v['acq_doy']:.0f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "points_index.csv"), index=False, float_format="%.6g")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
