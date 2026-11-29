#!/usr/bin/env python3
"""
One-off: example NAIP tiles where Landsat loss products miss NAIP-detected mortality, for review
(the north-south stripes of high missed shares in northern Idaho and northwest Montana,
loss_compare_west.py), plus the NAIP acquisition dates of missed vs flagged mortality hectares.

Uses the per-state extraction of loss_compare_state.py (west/<ST>_mortality.npz: mortality
hectares, n_trees >= 25, on the merged grid) and the merged map's acq_doy band. Missed = no
Hansen GFC or LCMS loss on >= 5% of the hectare in Y-10..Y. Tiles = that state-year's quarter-quads
(footprints from the tile files, EPSG:5070). Candidates: tile centre north of --min_lat and, for
MT, west of --mt_max_lon; ranked by missed mortality hectares among tiles where >= 50% of the
mortality hectares are missed. The top --n per state is copied with its clipped md1 points.

Output (--out): <ST>_<system_index>.tif, <ST>_<system_index>_points.gpkg, candidates.csv,
acq_dates_missed_vs_flagged.csv. Run through sbatch.
"""
import argparse
import glob
import os
import re
import shutil

import numpy as np
import pandas as pd

ROOT = "/scratch/rxv7nr/naip_pc"
W = os.path.join(ROOT, "_analysis", "loss_compare", "west")
REF = os.path.join(ROOT, "_merged", "hectares_merged_md1_clipped_watermasked_forest1985.tif")
BIT_EITHER_W10 = 3 * 3 + 1          # PRODUCTS.index("either") * 3 + WINDOWS.index("w10")


def qq(name):
    return "_".join(os.path.basename(name).split("_")[:3])


def tile_date(name):
    m = re.search(r"_(\d{8})", os.path.basename(name))
    return m.group(1) if m else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", default="ID,MT")
    ap.add_argument("--min_lat", type=float, default=47.0)
    ap.add_argument("--mt_max_lon", type=float, default=-112.0)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "_review", "missed_mortality_ID_MT"))
    a = ap.parse_args()
    import rasterio
    from rasterio.warp import transform_bounds, transform
    os.makedirs(a.out, exist_ok=True)
    ref = rasterio.open(REF)
    doy_band = list(ref.descriptions).index("acq_doy") + 1
    doy_all = ref.read(doy_band)
    cand_rows, date_rows = [], []
    for st in a.states.split(","):
        with np.load(os.path.join(W, f"{st}_mortality.npz")) as zf:
            z = {k: zf[k] for k in zf.files}
        y = int(z["year"])
        r, c = z["row"], z["col"]
        missed = ((z["flags"] >> BIT_EITHER_W10) & 1) == 0
        doy = doy_all[r, c]
        xs, ys = ref.transform * (c + 0.5, r + 0.5)
        for nm, m in (("missed", missed), ("flagged", ~missed)):
            d = doy[m]
            date_rows.append(dict(state=st, year=y, group=nm, hectares=int(m.sum()), doy_median=float(np.nanmedian(d)),
                                  share_before_may=float(np.mean(d < 121)), share_may_aug=float(np.mean((d >= 121) & (d <= 243))),
                                  share_after_aug=float(np.mean(d > 243))))
        tiles = [f for f in glob.glob(os.path.join(ROOT, f"{st}_{y}", "tiles", "*.tif")) if not f.endswith(".part.tif")]
        recs = []
        for f in tiles:
            with rasterio.open(f) as t:
                l, b, rr, tt = transform_bounds(t.crs, "EPSG:5070", *t.bounds, densify_pts=21)
            inside = (xs >= l) & (xs < rr) & (ys >= b) & (ys < tt)
            if not inside.any():
                continue
            lon, lat = transform("EPSG:5070", "EPSG:4326", [(l + rr) / 2], [(b + tt) / 2])
            recs.append(dict(state=st, year=y, system_index=os.path.basename(f)[:-4], path=f, lon=lon[0], lat=lat[0],
                             acq_date=tile_date(f), acq_doy_median=float(np.nanmedian(doy[inside])),
                             mortality_ha=int(inside.sum()), missed_ha=int((inside & missed).sum()),
                             missed_share=float(missed[inside].mean()),
                             n_trees_median=float(np.median(z["n_trees"][inside])),
                             nirv_median=float(np.nanmedian(z["nirv_summer"][inside]))))
        df = pd.DataFrame(recs)
        reg = (df.lat >= a.min_lat) & ((st != "MT") | (df.lon <= a.mt_max_lon))
        cand = df[reg & (df.missed_share >= 0.5)].sort_values("missed_ha", ascending=False)
        cand_rows.append(cand.head(25))
        print(f"\n{st} {y}: {len(df)} tiles with mortality hectares; {int(reg.sum())} in the region; "
              f"top candidates:", flush=True)
        print(cand.head(10)[["system_index", "acq_date", "acq_doy_median", "lat", "lon", "mortality_ha", "missed_ha",
                              "missed_share", "n_trees_median", "nirv_median"]].round(3).to_string(index=False), flush=True)
        print("acquisition months of all tiles in the region: " +
              ", ".join(f"{k}: {v}" for k, v in df[reg].acq_date.str[4:6].value_counts().sort_index().items()), flush=True)
        for _, t in cand.head(a.n).iterrows():
            shutil.copy2(t.path, os.path.join(a.out, f"{st}_{t.system_index}.tif"))
            pts = os.path.join(ROOT, f"{st}_{y}", "inference", "points_clipped", f"{t.system_index}.gpkg")
            if os.path.exists(pts):
                shutil.copy2(pts, os.path.join(a.out, f"{st}_{t.system_index}_points.gpkg"))
            print(f"  copied {t.system_index} (flown {t.acq_date})", flush=True)
    pd.concat(cand_rows).drop(columns="path").to_csv(os.path.join(a.out, "candidates.csv"), index=False, float_format="%.4g")
    dd = pd.DataFrame(date_rows)
    dd.to_csv(os.path.join(a.out, "acq_dates_missed_vs_flagged.csv"), index=False, float_format="%.4g")
    print("\nNAIP acquisition dates of mortality hectares (missed vs flagged, Y-10..Y):")
    print(dd.round(3).to_string(index=False))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
