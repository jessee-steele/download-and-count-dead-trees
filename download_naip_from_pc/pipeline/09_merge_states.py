#!/usr/bin/env python3
"""
Step 9 (PC) - Merge per-state maps on the 100 m hectare grid into one multi-state map.

--product hectares   (default) dead-tree maps of step 7 (md1)
--product landsat_vi Landsat NIRv/SAVI maps of step 12 (<ST_YEAR>/landsat_vi/landsat_vi_<ST>_<YEAR>.tif,
                     all their bands; output landsat_vi_merged.*; "fully covered" below means
                     valid_frac_matched >= 0.999 and the agreement check uses nirv_matched)

Inputs: <root>/<ST>_<YEAR>/hectares/hectares_<ST>_<YEAR>.tif (md1; maps with a different
PEAK_MIN_DISTANCE tag are skipped). For each state the most recent year is used; state-years
in --exclude (default CO_2023) are never used. Restrict with --states.

All step-7 maps sit on the same EPSG:5070 grid (100 m cells snapped to multiples of 100 m),
so cells line up exactly. Where more than one state's map has a value for a cell (border
quarter-quads imaged in both states' NAIP collections), every band is the per-cell average
of the maps that have a value there (NaN = no value; for forest_frac/acq_doy a NaN in one map
just leaves the others). Two bands are added:
  n_maps      number of state maps averaged in the cell
  year_mean   mean imagery year of those maps
Output bands: n_trees, n_trees_conf50, covered_frac, forest_frac, acq_doy, n_maps, year_mean
(float32, NaN = no map covers the cell; exact GDAL band statistics stored).

Outputs in --out_dir (default <root>/_merged):
  hectares_merged_md1.tif
  hectares_merged_md1_sources.csv   state, year, file, cells, extent
  hectares_merged_md1_overlap.csv   per pair of states sharing cells: cells, how many are
                                    fully covered (covered_frac >= 0.999) in both, and the
                                    agreement of n_trees there (as a check of the averaging)
The merge works in strips of rows, so memory stays bounded (whole-West grid ~ 20,000^2 cells).
Run through sbatch (jobs/merge.sbatch).
"""
import argparse
import csv
import glob
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_common as pc  # noqa: E402

BANDS = ["n_trees", "n_trees_conf50", "covered_frac", "forest_frac", "acq_doy"]
CELL = 100.0
PRODUCTS = {
    # dir / file prefix, bands (None = all bands of the maps), band marking cells the map covers,
    # coverage-fraction band and value band for the overlap check, output stem, md1 tag check
    "hectares": dict(dir="hectares", prefix="hectares", bands=BANDS, cov="n_trees", frac="covered_frac",
                     value="n_trees", out="hectares_merged_md1", check_md=True),
    "landsat_vi": dict(dir="landsat_vi", prefix="landsat_vi", bands=None, cov="n_tiles", frac="valid_frac_matched",
                       value="nirv_matched", out="landsat_vi_merged", check_md=False),
}


def find_maps(root, exclude, states, P):
    import rasterio
    found = {}
    for p in glob.glob(os.path.join(root, "*_*", P["dir"], f"{P['prefix']}_*_*.tif")):
        m = re.fullmatch(rf"{P['prefix']}_([A-Z]{{2}})_(\d{{4}})\.tif", os.path.basename(p))
        if not m:
            continue               # _md2 / _poscorr / other variants
        st, yr = m.group(1), int(m.group(2))
        if f"{st}_{yr}" in exclude or (states and st not in states):
            continue
        with rasterio.open(p) as s:
            md = s.tags().get("PEAK_MIN_DISTANCE", "1") if P["check_md"] else "1"
        if md != "1":
            print(f"  skip {p}: PEAK_MIN_DISTANCE {md}", flush=True)
            continue
        found.setdefault(st, []).append((yr, p))
    return {st: max(v) for st, v in sorted(found.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--product", choices=sorted(PRODUCTS), default="hectares")
    ap.add_argument("--exclude", default="CO_2023", help="Comma list of ST_YEAR never used")
    ap.add_argument("--states", default="", help="Comma list of states to merge (default: all found)")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--strip_rows", type=int, default=1000)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    exclude = {s.strip().upper() for s in a.exclude.split(",") if s.strip()}
    states = {s.strip().upper() for s in a.states.split(",") if s.strip()}
    out_dir = a.out_dir or os.path.join(a.root, "_merged")
    os.makedirs(out_dir, exist_ok=True)
    P = PRODUCTS[a.product]
    stem = os.path.join(out_dir, P["out"])
    if os.path.exists(stem + ".tif") and not a.overwrite:
        sys.exit(f"{stem}.tif exists; use --overwrite")

    maps = find_maps(a.root, exclude, states, P)
    if not maps:
        sys.exit(f"No {a.product} maps found.")
    bands = P["bands"]
    if bands is None:
        with rasterio.open(next(iter(maps.values()))[1]) as s:
            bands = [d for d in s.descriptions if d]
    OUT_BANDS = bands + ["n_maps", "year_mean"]
    i_cov, i_frac, i_val = bands.index(P["cov"]), bands.index(P["frac"]), bands.index(P["value"])
    src = {}
    for st, (yr, p) in maps.items():
        s = rasterio.open(p)
        if s.crs.to_epsg() != 5070 or abs(s.transform.a - CELL) > 1e-6 or abs(s.transform.e + CELL) > 1e-6:
            sys.exit(f"{p}: not the 100 m EPSG:5070 grid")
        if abs(s.transform.c / CELL - round(s.transform.c / CELL)) > 1e-6 or \
                abs(s.transform.f / CELL - round(s.transform.f / CELL)) > 1e-6:
            sys.exit(f"{p}: grid not snapped to multiples of 100 m")
        desc = list(s.descriptions)
        missing = [b for b in bands if b not in desc]
        if missing:
            sys.exit(f"{p}: missing bands {missing}")
        src[st] = dict(ds=s, year=yr, path=p, bidx=[desc.index(b) + 1 for b in bands],
                       col0=int(round(s.transform.c / CELL)), row0=int(round(-s.transform.f / CELL)))
        print(f"  {st}: {yr}  {p}  ({s.width} x {s.height} cells)", flush=True)

    # union grid: column index = x / 100, "row index" = -y_top / 100 (rows grow southwards)
    c0 = min(v["col0"] for v in src.values())
    r0 = min(v["row0"] for v in src.values())
    c1 = max(v["col0"] + v["ds"].width for v in src.values())
    r1 = max(v["row0"] + v["ds"].height for v in src.values())
    W, H = c1 - c0, r1 - r0
    print(f"Union grid {W} x {H} cells ({W * CELL / 1e3:.0f} x {H * CELL / 1e3:.0f} km), "
          f"{len(src)} states, strips of {a.strip_rows} rows", flush=True)

    prof = dict(driver="GTiff", width=W, height=H, count=len(OUT_BANDS), dtype="float32", nodata=np.nan,
                crs="EPSG:5070", transform=from_origin(c0 * CELL, -r0 * CELL, CELL, CELL),
                compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256, bigtiff="YES")
    nb = len(OUT_BANDS)
    st_n = np.zeros(nb, np.int64)
    st_sum = np.zeros(nb)
    st_sq = np.zeros(nb)
    st_min = np.full(nb, np.inf)
    st_max = np.full(nb, -np.inf)
    pairs = {}
    names = sorted(src)
    cells_by_state = {st: 0 for st in names}
    t0 = time.time()
    tmp = stem + ".part.tif"
    with rasterio.open(tmp, "w", **prof) as dst:
        for rs in range(0, H, a.strip_rows):
            h = min(a.strip_rows, H - rs)
            vals = {}     # state -> (len(BANDS), h, W) float32 for the states touching this strip
            for st in names:
                v = src[st]
                lr0 = rs + r0 - v["row0"]           # strip rows in the state's own row numbers
                if lr0 + h <= 0 or lr0 >= v["ds"].height:
                    continue
                win = Window(c0 - v["col0"], lr0, W, h)       # boundless read onto the union columns
                x = v["ds"].read(v["bidx"], window=win, boundless=True, fill_value=np.nan).astype(np.float32)
                vals[st] = x
            S = np.zeros((len(bands), h, W))
            N = np.zeros((len(bands), h, W), np.int16)
            Y = np.zeros((h, W))
            M = np.zeros((h, W), np.int16)        # maps with a value (any band finite = map covers the cell)
            for st, x in vals.items():
                fin = np.isfinite(x)
                S += np.where(fin, x, 0)
                N += fin
                cov = fin[i_cov]                 # NaN exactly where the map has no cell (n_trees / n_tiles)
                M += cov
                Y += cov * src[st]["year"]
                cells_by_state[st] += int(cov.sum())
            out = np.full((nb, h, W), np.nan, np.float32)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[:len(bands)] = np.where(N > 0, S / np.maximum(N, 1), np.nan)
                out[len(bands)] = np.where(M > 0, M, np.nan)
                out[len(bands) + 1] = np.where(M > 0, Y / np.maximum(M, 1), np.nan)
            dst.write(out, window=Window(0, rs, W, h))
            for b in range(nb):
                f = out[b][np.isfinite(out[b])]
                if f.size:
                    st_n[b] += f.size
                    st_sum[b] += f.sum(dtype=np.float64)
                    st_sq[b] += np.square(f, dtype=np.float64).sum()
                    st_min[b] = min(st_min[b], f.min())
                    st_max[b] = max(st_max[b], f.max())
            # overlap bookkeeping (pairs of states with a value in the same cell)
            ks = list(vals)
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    A, B = vals[ks[i]], vals[ks[j]]
                    both = np.isfinite(A[i_cov]) & np.isfinite(B[i_cov])
                    if not both.any():
                        continue
                    full = both & (A[i_frac] >= 0.999) & (B[i_frac] >= 0.999) & np.isfinite(A[i_val]) & np.isfinite(B[i_val])
                    comp = both & (A[i_frac] + B[i_frac] <= 1.001)
                    d = pairs.setdefault((ks[i], ks[j]), dict(cells=0, full_both=0, complementary=0,
                                                              n_a=0.0, n_b=0.0, sad=0.0))
                    d["cells"] += int(both.sum())
                    d["full_both"] += int(full.sum())
                    d["complementary"] += int(comp.sum())
                    d["n_a"] += float(A[i_val][full].sum())
                    d["n_b"] += float(B[i_val][full].sum())
                    d["sad"] += float(np.abs(A[i_val][full] - B[i_val][full]).sum())
            if (rs // a.strip_rows) % 5 == 0:
                print(f"  rows {rs + h}/{H} ({time.time() - t0:.0f}s)", flush=True)
        dst.descriptions = tuple(OUT_BANDS)
        for b in range(nb):
            if st_n[b]:
                mean = st_sum[b] / st_n[b]
                sd = np.sqrt(max(st_sq[b] / st_n[b] - mean ** 2, 0))
                dst.update_tags(b + 1, STATISTICS_MINIMUM=f"{st_min[b]:.6g}", STATISTICS_MAXIMUM=f"{st_max[b]:.6g}",
                                STATISTICS_MEAN=f"{mean:.6g}", STATISTICS_STDDEV=f"{sd:.6g}",
                                STATISTICS_VALID_PERCENT=f"{100.0 * st_n[b] / (W * H):.4g}")
        if a.product == "hectares":
            dst.update_tags(PEAK_MIN_DISTANCE="1")
        dst.update_tags(PRODUCT=a.product, MERGE_RULE="per-cell mean of the state maps with a value",
                        SOURCES=";".join(f"{st}_{src[st]['year']}" for st in names))
    os.replace(tmp, stem + ".tif")

    with open(stem + "_sources.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state", "year", "file", "cells_with_value", "width", "height", "left_x", "top_y"])
        for st in names:
            s = src[st]["ds"]
            w.writerow([st, src[st]["year"], src[st]["path"], cells_by_state[st], s.width, s.height,
                        s.transform.c, s.transform.f])
    with open(stem + "_overlap.csv", "w", newline="") as f:
        w = csv.writer(f)
        v = P["value"]
        w.writerow(["state_a", "year_a", "state_b", "year_b", "cells_both", "fully_covered_both",
                    "complementary_cover", f"{v}_a_sum_full", f"{v}_b_sum_full", "mean_abs_diff_full"])
        for (A, B), d in sorted(pairs.items()):
            w.writerow([A, src[A]["year"], B, src[B]["year"], d["cells"], d["full_both"], d["complementary"],
                        round(d["n_a"], 3), round(d["n_b"], 3), round(d["sad"] / max(d["full_both"], 1), 4)])
    n_cells = st_n[OUT_BANDS.index("n_maps")]
    print(f"\nWrote {stem}.tif ({os.path.getsize(stem + '.tif') / 1e9:.2f} GB) in {time.time() - t0:.0f}s; "
          f"{n_cells:,} cells with a value", flush=True)
    print("Overlap between states (cells with a value in both maps; averaged):", flush=True)
    if not pairs:
        print("  none", flush=True)
    for (A, B), d in sorted(pairs.items()):
        ratio = d["n_b"] / d["n_a"] if d["n_a"] else float("nan")
        print(f"  {A} {src[A]['year']} / {B} {src[B]['year']}: {d['cells']:,} cells; fully covered in both "
              f"{d['full_both']:,}; covers adding to <= 1 (complementary) {d['complementary']:,}; "
              f"in fully covered cells {P['value']} {B}/{A} {ratio:.3f}, mean |diff| {d['sad'] / max(d['full_both'], 1):.4f}",
              flush=True)
    for st in names:
        src[st]["ds"].close()


if __name__ == "__main__":
    main()
