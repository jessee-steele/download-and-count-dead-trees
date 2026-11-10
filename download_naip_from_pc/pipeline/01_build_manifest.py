#!/usr/bin/env python3
"""
Step 1 (PC) - Build the tile manifest for one state-year from Planetary Computer.

Lists the PC NAIP items flown for the state in the given year (PC tags each item
with the state whose flight it belongs to, so neighbouring states' border tiles
are not included), keeps one item per quarter-quad (flight closest to peak growing
season, July 15), and measures NLCD 2008 forest inside each item footprint using
the local mask from 00_export_nlcd_forest.py. A tile is marked for download if its
footprint overlaps at least one forest pixel AND its forest fraction is at least
--min_forest_frac.

Output: <root>/<ST>_<YEAR>/manifest.csv (+ manifest_meta.txt)
Run through sbatch (see jobs/manifest.sbatch). No Earth Engine use.
"""

import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_common as pc  # noqa: E402

# Peak growing season (MM-DD). Where a quarter-quad was flown more than once in the
# year, the flight closest to this date is kept.
PEAK_GROWING_SEASON = "07-15"


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--root", default=pc.DEFAULT_ROOT)
    p.add_argument("--min_forest_frac", type=float, default=0.10,
                   help="Minimum NLCD 2008 forest fraction of the footprint (0 = any forest pixel)")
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
            wait = min(300, int(10 * (1.8 ** attempt) + random.uniform(0, 10)))
            print(f"  {what}: attempt {attempt} failed ({e}); retrying in {wait}s", flush=True)
            time.sleep(wait)


def list_items(state, year):
    import pystac_client
    client = pystac_client.Client.open(pc.STAC_URL)
    search = client.search(collections=[pc.COLLECTION],
                           query={"naip:state": {"eq": state.lower()}, "naip:year": {"eq": str(year)}})
    rows = []
    for it in search.items():
        rows.append({
            "item_id": it.id,
            "datetime": it.properties.get("datetime"),
            "gsd": it.properties.get("gsd"),
            "href": it.assets["image"].href,
            "geometry": it.geometry,
        })
    return rows


def forest_stats(mask_file, geoms):
    """For each lon/lat footprint: (forest_px touched, forest fraction of valid pixel centres)."""
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from rasterio.windows import from_bounds
    out = []
    with rasterio.open(mask_file) as src:
        for g in geoms:
            gm = transform_geom("EPSG:4326", src.crs, g)
            xs = [c[0] for ring in gm["coordinates"] for c in ring] if gm["type"] == "Polygon" else \
                 [c[0] for poly in gm["coordinates"] for ring in poly for c in ring]
            ys = [c[1] for ring in gm["coordinates"] for c in ring] if gm["type"] == "Polygon" else \
                 [c[1] for poly in gm["coordinates"] for ring in poly for c in ring]
            win = from_bounds(min(xs), min(ys), max(xs), max(ys), src.transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            arr = src.read(1, window=win, boundless=False)
            tr = src.window_transform(win)
            touched = ~geometry_mask([gm], arr.shape, tr, all_touched=True)
            centres = ~geometry_mask([gm], arr.shape, tr, all_touched=False)
            forest_px = int(((arr == pc.MASK_FOREST) & touched).sum())
            valid = (arr != pc.MASK_NODATA) & centres
            frac = float(((arr == pc.MASK_FOREST) & centres).sum() / valid.sum()) if valid.any() else np.nan
            out.append((forest_px, frac))
    return out


def main():
    a = get_args()
    state = a.state.upper()
    if state in pc.NON_CONUS:
        sys.exit(f"{state}: NLCD 2008 covers CONUS only; cannot build a forest manifest.")
    if a.year < pc.PC_FIRST_YEAR:
        sys.exit(f"{state} {a.year}: Planetary Computer NAIP starts in {pc.PC_FIRST_YEAR}; not available.")
    mask = pc.mask_path(a.root, state)
    if not os.path.exists(mask):
        sys.exit(f"No NLCD 2008 forest mask for {state}: {mask}\nRun first:  ./submit.sh nlcd {state}")

    p = pc.paths(a.root, state, a.year)
    if os.path.exists(p["manifest"]) and not a.overwrite:
        sys.exit(f"Manifest already exists: {p['manifest']}\n"
                 f"Use --overwrite only if no downloads have been submitted for {state} {a.year}.")
    os.makedirs(p["base"], exist_ok=True)

    print(f"Listing Planetary Computer NAIP items for {state} {a.year} ...", flush=True)
    items = with_retries(lambda: list_items(state, a.year), "STAC search")
    if not items:
        sys.exit(f"No PC NAIP items for {state} {a.year}. Check the year: ./submit.sh years {state}")
    df = pd.DataFrame(items)
    df["system_index"] = df["item_id"].map(pc.system_index_from_item_id)
    df["tile_id"] = df["system_index"].map(pc.quarter_quad_id)
    acq = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None).dt.normalize()
    df["acq_date"] = acq.dt.date.astype(str)
    print(f"  {len(df)} items, {df['tile_id'].nunique()} unique quarter-quads", flush=True)

    # One item per quarter-quad.
    # Rule (from the project lead): "We want to choose whichever flight is closest to
    # peak growing season. Let's say that peak growing season is July 15th. Whichever
    # flight is closer to that date should be chosen."
    # Distance is in days from July 15 of the image's own year (before or after both
    # count). Exact ties go to the later acquisition so the choice is deterministic.
    peak = pd.to_datetime(acq.dt.year.astype(str) + f"-{PEAK_GROWING_SEASON}")
    df["days_from_peak"] = (acq - peak).dt.days.abs()
    df = df.sort_values(["tile_id", "days_from_peak", "acq_date"], ascending=[True, True, False])
    df["note"] = ""
    dup = df.duplicated("tile_id", keep="first")
    df.loc[dup, "note"] = "duplicate_quarter_quad"

    print(f"Forest stats from {mask} ...", flush=True)
    keep = df[~dup]
    stats = forest_stats(mask, keep["geometry"].tolist())
    df.loc[~dup, "forest_px"] = [s[0] for s in stats]
    df.loc[~dup, "forest_frac"] = [s[1] for s in stats]
    df["forest_px"] = pd.to_numeric(df["forest_px"]).fillna(0).astype(int)
    df["forest_frac"] = pd.to_numeric(df["forest_frac"]).round(5)

    has_forest = df["forest_px"] > 0
    enough = df["forest_frac"].fillna(0) >= a.min_forest_frac
    df["download"] = (~dup) & has_forest & enough
    df.loc[~dup & ~has_forest, "note"] = "no_forest"
    df.loc[~dup & has_forest & ~enough, "note"] = f"forest_frac<{a.min_forest_frac:g}"

    cols = ["tile_id", "system_index", "item_id", "acq_date", "days_from_peak", "gsd",
            "forest_px", "forest_frac", "download", "note", "href"]
    tmp = p["manifest"] + ".tmp"
    df.sort_values("system_index")[cols].to_csv(tmp, index=False)
    os.replace(tmp, p["manifest"])

    n_dl = int(df["download"].sum())
    counts = df["note"].value_counts()
    gsd = df.loc[df["download"], "gsd"].value_counts().to_dict()
    with open(p["meta"], "w") as f:
        f.write(f"created_utc: {pc.now_utc()}\nsource: Microsoft Planetary Computer STAC {pc.STAC_URL} "
                f"collection={pc.COLLECTION}\nstate: {state}\nyear: {a.year}\n"
                f"nlcd_mask: {mask} (from EE {pc.NLCD_IMAGE})\nforest_classes: {pc.FOREST_CLASSES}\n"
                f"rule: footprint overlaps >= 1 forest pixel and forest_frac >= {a.min_forest_frac}\n"
                f"dedupe: one item per quarter-quad, closest to peak growing season ({PEAK_GROWING_SEASON}); ties -> later\n"
                f"items: {len(df)}\nquarter_quads: {int((~dup).sum())}\n"
                f"no_forest: {int(counts.get('no_forest', 0))}\n"
                f"below_min_forest_frac: {int(counts.get(f'forest_frac<{a.min_forest_frac:g}', 0))}\n"
                f"to_download: {n_dl}\nnative_gsd_of_downloads: {gsd}\n")

    print(f"\nManifest: {p['manifest']}", flush=True)
    print(f"  items {len(df)} | duplicates dropped {int(dup.sum())} | no forest {int(counts.get('no_forest', 0))} | "
          f"below {a.min_forest_frac:g} forest {int(counts.get(f'forest_frac<{a.min_forest_frac:g}', 0))} | "
          f"to download {n_dl} | native gsd {gsd}", flush=True)


if __name__ == "__main__":
    main()
