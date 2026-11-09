#!/usr/bin/env python3
"""
Step 1 - Build the tile manifest for one state-year.

Lists every NAIP DOQQ image intersecting the state in the given year, keeps one
image per quarter-quad (the flight closest to peak growing season, July 15),
and measures NLCD 2008 forest
(classes 41/42/43/90) inside each image footprint. A tile is marked for download
if its footprint overlaps at least one NLCD forest pixel.

Output: <root>/<ST>_<YEAR>/manifest.csv (+ manifest_meta.txt)
Run through sbatch (see jobs/manifest.sbatch); it only issues Earth Engine queries.
"""

import argparse
import os
import random
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import naip_common as nc  # noqa: E402

# Peak growing season (MM-DD). Where a quarter-quad was flown more than once in the
# year, the flight closest to this date is kept.
PEAK_GROWING_SEASON = "07-15"


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", required=True, help="Two-letter state code, e.g. CO")
    p.add_argument("--year", type=int, required=True, help="NAIP acquisition year, e.g. 2021")
    p.add_argument("--root", default=nc.DEFAULT_ROOT, help="Pipeline root on scratch")
    p.add_argument("--key_path", default=nc.DEFAULT_KEY_PATH, help="Service-account key JSON")
    p.add_argument("--chunk", type=int, default=200, help="Tiles per Earth Engine forest query")
    p.add_argument("--overwrite", action="store_true",
                   help="Replace an existing manifest. Download chunk numbering depends on it, "
                        "so only do this before downloads start.")
    return p.parse_args()


def with_retries(fn, what, tries=6):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == tries:
                raise
            wait = min(300, int(15 * (1.8 ** attempt) + random.uniform(0, 10)))
            print(f"  {what}: attempt {attempt} failed ({e}); retrying in {wait}s", flush=True)
            time.sleep(wait)


def main():
    a = get_args()
    state = a.state.upper()
    if state in nc.NON_CONUS:
        sys.exit(f"{state}: NLCD 2008 covers CONUS only; cannot build a forest manifest.")

    p = nc.paths(a.root, state, a.year)
    if os.path.exists(p["manifest"]) and not a.overwrite:
        sys.exit(f"Manifest already exists: {p['manifest']}\n"
                 f"Use --overwrite only if no downloads have been submitted for {state} {a.year}.")
    os.makedirs(p["base"], exist_ok=True)

    ee = nc.init_ee(a.key_path)
    states = ee.FeatureCollection(nc.STATES_COLLECTION).filter(ee.Filter.eq("STUSPS", state))
    if with_retries(lambda: states.size().getInfo(), "state lookup") != 1:
        sys.exit(f"State code {state!r} not found in {nc.STATES_COLLECTION}.")
    state_geom = states.geometry()

    naip = (ee.ImageCollection(nc.NAIP_COLLECTION)
            .filterBounds(state_geom)
            .filterDate(f"{a.year}-01-01", f"{a.year + 1}-01-01"))  # end date is exclusive

    print(f"Listing NAIP images for {state} {a.year} ...", flush=True)
    idx = with_retries(lambda: naip.aggregate_array("system:index").getInfo(), "list index")
    t0 = with_retries(lambda: naip.aggregate_array("system:time_start").getInfo(), "list dates")
    if not idx:
        sys.exit(f"No NAIP images found for {state} {a.year}. Check the year (NAIP is flown every 2-3 years).")
    if len(idx) != len(t0):
        sys.exit("Earth Engine returned mismatched index/date lists; rerun.")

    df = pd.DataFrame({"system_index": idx, "time_start": t0})
    df["tile_id"] = df["system_index"].map(nc.quarter_quad_id)
    df["acq_date"] = pd.to_datetime(df["time_start"], unit="ms", utc=True).dt.date.astype(str)
    print(f"  {len(df)} images, {df['tile_id'].nunique()} unique quarter-quads", flush=True)

    # One image per quarter-quad. Duplicates come from re-flights or a neighbouring
    # state's flight covering a border quarter-quad.
    # Rule (from the project lead): "We want to choose whichever flight is closest to
    # peak growing season. Let's say that peak growing season is July 15th. Whichever
    # flight is closer to that date should be chosen."
    # Distance is in days from July 15 of the image's own year (before or after both
    # count). Exact ties go to the later acquisition so the choice is deterministic.
    acq = pd.to_datetime(df["time_start"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    peak = pd.to_datetime(acq.dt.year.astype(str) + f"-{PEAK_GROWING_SEASON}")
    df["days_from_peak"] = (acq - peak).dt.days.abs()
    df = df.sort_values(["tile_id", "days_from_peak", "time_start"], ascending=[True, True, False])
    df["note"] = ""
    dup = df.duplicated("tile_id", keep="first")
    df.loc[dup, "note"] = "duplicate_quarter_quad"
    keep_ids = df.loc[~dup, "system_index"].tolist()

    # Forest stats per footprint. NLCD 2008 remapped to 1 = forest, 0 = other.
    # Weighted reducers count partially covered edge pixels by their covered
    # fraction, so forest_px > 0 means the footprint overlaps >= 1 forest pixel.
    nlcd = ee.Image(nc.NLCD_IMAGE).select(nc.NLCD_BAND)
    forest = nlcd.remap(nc.FOREST_CLASSES, [1] * len(nc.FOREST_CLASSES), 0).rename("forest")
    reducer = ee.Reducer.sum().combine(ee.Reducer.mean(), sharedInputs=True)

    stats = {}
    n_chunks = (len(keep_ids) + a.chunk - 1) // a.chunk
    for i in range(n_chunks):
        ids = keep_ids[i * a.chunk:(i + 1) * a.chunk]
        fc = (naip.filter(ee.Filter.inList("system:index", ids))
              .map(lambda img: ee.Feature(img.geometry(), {"system_index": img.get("system:index")})))
        res = forest.reduceRegions(collection=fc, reducer=reducer, crs=nlcd.projection(), scale=30)
        res = res.select(["system_index", "sum", "mean"], retainGeometry=False)
        feats = with_retries(lambda: res.getInfo()["features"], f"forest chunk {i + 1}/{n_chunks}")
        for f in feats:
            pr = f["properties"]
            stats[pr["system_index"]] = (pr.get("sum"), pr.get("mean"))
        print(f"  forest stats {i + 1}/{n_chunks} ({len(stats)}/{len(keep_ids)} tiles)", flush=True)

    missing = set(keep_ids) - set(stats)
    if missing:
        sys.exit(f"Forest stats missing for {len(missing)} tiles (e.g. {sorted(missing)[:3]}); rerun.")

    df["forest_px"] = df["system_index"].map(lambda s: stats.get(s, (None, None))[0])
    df["forest_frac"] = df["system_index"].map(lambda s: stats.get(s, (None, None))[1])
    df["forest_px"] = pd.to_numeric(df["forest_px"]).fillna(0).round(2)
    df["forest_frac"] = pd.to_numeric(df["forest_frac"]).round(5)
    df["download"] = (~dup) & (df["forest_px"] > 0)
    df.loc[~dup & (df["forest_px"] <= 0), "note"] = "no_forest"

    cols = ["tile_id", "system_index", "acq_date", "days_from_peak", "forest_px", "forest_frac", "download", "note"]
    tmp = p["manifest"] + ".tmp"
    df.sort_values("system_index")[cols].to_csv(tmp, index=False)
    os.replace(tmp, p["manifest"])

    n_dl = int(df["download"].sum())
    with open(p["meta"], "w") as f:
        f.write(f"created_utc: {nc.now_utc()}\nstate: {state}\nyear: {a.year}\n"
                f"naip_collection: {nc.NAIP_COLLECTION}\nnlcd_image: {nc.NLCD_IMAGE}\n"
                f"forest_classes: {nc.FOREST_CLASSES}\nrule: footprint overlaps >= 1 forest pixel\n"
                f"dedupe: one image per quarter-quad, closest to peak growing season ({PEAK_GROWING_SEASON}); ties -> later\n"
                f"images: {len(df)}\nquarter_quads: {int((~dup).sum())}\n"
                f"no_forest: {int((df['note'] == 'no_forest').sum())}\n"
                f"to_download: {n_dl}\n")

    print(f"\nManifest: {p['manifest']}", flush=True)
    print(f"  images {len(df)} | duplicates dropped {int(dup.sum())} | "
          f"no forest {int((df['note'] == 'no_forest').sum())} | to download {n_dl}", flush=True)


if __name__ == "__main__":
    main()
