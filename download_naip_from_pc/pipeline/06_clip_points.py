#!/usr/bin/env python3
"""
Step 6 (PC) - Clip each tile's detected points to the tile's own quarter-quad cell.

Why: a NAIP DOQQ image covers its USGS quarter-quadrangle (3.75' x 3.75' in NAD83
lat/lon) plus a buffer on every side (measured on 360 CO 2021 tiles: the cell edge is 198-203 m
inside the image at its closest),
so neighbouring tiles share a strip ~400-550 m wide and a tree in that strip is detected in both.
Quarter-quad cells tile the map with no gaps or overlaps, so keeping only the points
inside each tile's own cell counts every tree once. It also drops detections near
image edges, where the model sees partial context.

Cell from the tile name m_LLOOOQQ_cc (e.g. m_3610301_nw):
  LL = latitude of the 1-degree block's south edge, OOO = west longitude of its east edge;
  QQ = 7.5' quad 01-64, numbered west->east then north->south from the block's NW corner;
  cc = quarter (ne/nw/se/sw) of that quad.
  m_3610301_nw -> lon -104.0000..-103.9375, lat 36.9375..37.0000 (checked against the
  image footprints). Each tile is also checked: its cell must lie inside the image.

A point is kept when west <= lon < east and south <= lat < north (NAD83, EPSG:4269):
half-open edges, so a point exactly on a shared edge belongs to one cell only.
Output: inference/points_clipped/<system_index>.gpkg (tile CRS; columns conf, the
min_distance flags md1/md2 when present, system_index, qq_id) and inference/clip_ledger.csv. Rerunning is safe (skips done tiles).
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_common as pc  # noqa: E402

QQ_DEG = 3.75 / 60          # quarter-quad size in degrees
LEDGER_FIELDS = ["time", "system_index", "qq_id", "status", "n_in", "n_kept", "kept_frac",
                 "cell_w", "cell_e", "cell_s", "cell_n", "min_buffer_m", "message"]


def qq_cell(system_index):
    """'m_3610301_nw_13_060_20210708' -> (west, south, east, north) in NAD83 degrees."""
    parts = system_index.split("_")
    code, quarter = parts[1], parts[2].lower()
    if len(code) != 7 or not code.isdigit() or quarter not in ("ne", "nw", "se", "sw"):
        raise ValueError(f"cannot parse quarter-quad from {system_index}")
    lat0, lon0, quad = int(code[:2]), int(code[2:5]), int(code[5:7])
    if not 1 <= quad <= 64:
        raise ValueError(f"quad number {quad} out of range in {system_index}")
    row, col = divmod(quad - 1, 8)
    north = lat0 + 1 - row * 0.125
    west = -(lon0 + 1) + col * 0.125
    north -= QQ_DEG if quarter[0] == "s" else 0
    west += QQ_DEG if quarter[1] == "e" else 0
    return west, north - QQ_DEG, west + QQ_DEG, north


def min_buffer_m(tile_tif, cell):
    """Smallest distance (m) from the cell to the image edge; negative = cell not covered."""
    import rasterio
    from pyproj import Transformer
    w, s, e, n = cell
    with rasterio.open(tile_tif) as src:
        b = src.bounds
        tr = Transformer.from_crs("EPSG:4269", src.crs, always_xy=True)
    # cell edges are lines of constant lat/lon; sample them densely in the tile CRS
    k = 50
    xs, ys = [], []
    for i in range(k + 1):
        f = i / k
        for lon, lat in ((w + f * (e - w), s), (w + f * (e - w), n), (w, s + f * (n - s)), (e, s + f * (n - s))):
            x, y = tr.transform(lon, lat)
            xs.append(x); ys.append(y)
    return min(min(xs) - b.left, b.right - max(xs), min(ys) - b.bottom, b.top - max(ys))


def append_ledger(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if new:
            wtr.writeheader()
        wtr.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--inference_subdir", default="inference")
    ap.add_argument("--min_buffer", type=float, default=0.0,
                    help="Fail a tile whose cell comes closer than this (m) to the image edge")
    a = ap.parse_args()

    import geopandas as gpd
    import numpy as np
    from pyproj import Transformer

    p = pc.paths(a.root, a.state.upper(), a.year)
    inf = os.path.join(p["base"], a.inference_subdir)
    d_in, d_out = os.path.join(inf, "points"), os.path.join(inf, "points_clipped")
    os.makedirs(d_out, exist_ok=True)
    ledger = os.path.join(inf, "clip_ledger.csv")
    files = sorted(f for f in os.listdir(d_in) if f.endswith(".gpkg")) if os.path.isdir(d_in) else []
    print(f"{a.state.upper()} {a.year}: {len(files)} point files in {d_in}", flush=True)

    n_ok = n_skip = n_fail = 0
    tot_in = tot_kept = 0
    for fname in files:
        sid = fname[:-5]
        out = os.path.join(d_out, fname)
        if os.path.exists(out):
            n_skip += 1
            continue
        row = {"time": pc.now_utc(), "system_index": sid, "qq_id": pc.quarter_quad_id(sid)}
        try:
            t0 = time.time()
            cell = qq_cell(sid)
            row.update(cell_w=round(cell[0], 6), cell_s=round(cell[1], 6),
                       cell_e=round(cell[2], 6), cell_n=round(cell[3], 6))
            buf = min_buffer_m(pc.tile_path(p["tiles"], sid), cell)
            row["min_buffer_m"] = round(buf, 1)
            if buf < a.min_buffer:
                raise RuntimeError(f"cell not inside the image (min buffer {buf:.1f} m)")
            g = gpd.read_file(os.path.join(d_in, fname))
            if len(g):
                tr = Transformer.from_crs(g.crs, "EPSG:4269", always_xy=True)
                lon, lat = tr.transform(g.geometry.x.to_numpy(), g.geometry.y.to_numpy())
                keep = (lon >= cell[0]) & (lon < cell[2]) & (lat >= cell[1]) & (lat < cell[3])
                g = g.loc[np.asarray(keep)].copy()
                n_in = len(keep)
            else:
                n_in = 0
            g["system_index"] = sid
            g["qq_id"] = row["qq_id"]
            tmp = out[:-5] + ".part.gpkg"
            g.to_file(tmp, driver="GPKG", layer="points")
            os.replace(tmp, out)
            row.update(status="clipped", n_in=n_in, n_kept=len(g),
                       kept_frac=round(len(g) / n_in, 4) if n_in else "")
            n_ok += 1
            tot_in += n_in; tot_kept += len(g)
            print(f"{sid}: kept {len(g)} of {n_in} points ({row['kept_frac']}), "
                  f"cell buffer >= {buf:.0f} m, {time.time() - t0:.1f}s", flush=True)
        except Exception as e:
            row.update(status="failed", message=f"{type(e).__name__}: {e}"[:500])
            n_fail += 1
            print(f"{sid}: FAILED {row['message']}", flush=True)
        append_ledger(ledger, row)

    frac = f" ({tot_kept / tot_in:.1%} of points kept)" if tot_in else ""
    print(f"\nClipped {n_ok} tiles{frac}, {n_skip} already done, {n_fail} failed.", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
