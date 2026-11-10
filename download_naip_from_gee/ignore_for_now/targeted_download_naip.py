#!/usr/bin/env python3
"""
Download NAIP image tiles intersecting the coordinates and acquisition years
listed in a CSV.

Expected CSV columns:
    lat, lon, state, year

The script:
  * searches only around each supplied coordinate and within that row's year;
  * deduplicates tiles that cover multiple CSV points;
  * downloads each unique NAIP tile once;
  * writes a manifest connecting CSV rows/points to the NAIP tile(s) found;
  * skips already-downloaded tiles when rerun.

This downloads the full NAIP source tile(s) intersecting each point, rather than
clipping imagery to a small point buffer.
"""

import argparse
import os
import re
import time
import random
from pathlib import Path

import ee
import geemap
import pandas as pd


# ---- Earth Engine authentication: adapted from the supplied downloader ----
SERVICE_ACCOUNT = "hpc-access@naip-dead-trees.iam.gserviceaccount.com"
KEY_PATH = "/home/rxv7nr/download_naip_from_gee/keys/naip-dead-trees-aa5ecf5f7939.json"
EE_PROJECT = "naip-dead-trees"


def safe_name(value):
    """Make a string safe for use in a filename."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def initialize_ee():
    credentials = ee.ServiceAccountCredentials(SERVICE_ACCOUNT, KEY_PATH)
    ee.Initialize(credentials, project=EE_PROJECT)


def get_args():
    parser = argparse.ArgumentParser(
        description="Download only NAIP tiles intersecting CSV coordinates for their listed years."
    )
    parser.add_argument(
        "--csv", required=True,
        help="Input CSV containing lat, lon, state, and year columns."
    )
    parser.add_argument(
        "--out_dir", default="/scratch/rxv7nr/NAIP_targeted",
        help="Directory where NAIP GeoTIFFs and manifests will be saved."
    )
    parser.add_argument(
        "--scale", type=float, default=0.6,
        help="Output pixel size in meters (default: 0.6)."
    )
    parser.add_argument(
        "--max_retries", type=int, default=6,
        help="Maximum retries for a tile download."
    )
    parser.add_argument(
        "--pause", type=float, default=1.0,
        help="Seconds to pause between tile downloads."
    )
    return parser.parse_args()


def main():
    args = get_args()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    required = {"lat", "lon", "state", "year"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {', '.join(sorted(missing))}. "
            f"Found columns: {', '.join(df.columns)}"
        )

    # Keep the original row number for traceability (CSV header is row 1).
    df = df.copy()
    df["source_csv_row"] = range(2, len(df) + 2)
    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
    df["lat"] = pd.to_numeric(df["lat"], errors="raise")
    df["lon"] = pd.to_numeric(df["lon"], errors="raise")
    if df[["lat", "lon", "year"]].isna().any().any():
        raise ValueError("CSV contains missing latitude, longitude, or year values.")

    initialize_ee()
    collection = ee.ImageCollection("USDA/NAIP/DOQQ")

    # Each unique tile is downloaded once even if many points fall within it.
    tiles = {}
    manifest_rows = []

    print(f"Loaded {len(df)} coordinate/year records from {args.csv}", flush=True)

    for i, row in df.iterrows():
        lat = float(row["lat"])
        lon = float(row["lon"])
        year = int(row["year"])
        state = safe_name(row["state"])
        point = ee.Geometry.Point([lon, lat])

        # filterDate's end is exclusive, so use Jan 1 of the following year.
        candidates = (
            collection
            .filterBounds(point)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        )

        # Retrieve only the candidate image IDs and dates, not imagery pixels.
        metadata = candidates.map(
            lambda image: ee.Feature(
                None,
                {
                    "system_index": image.get("system:index"),
                    "system_time_start": image.get("system:time_start"),
                },
            )
        ).getInfo()

        features = metadata.get("features", [])
        if not features:
            manifest_rows.append({
                "source_csv_row": int(row["source_csv_row"]),
                "state": row["state"],
                "year": year,
                "lat": lat,
                "lon": lon,
                "tile_system_index": "",
                "tile_filename": "",
                "status": "NO_TILE_FOUND",
                "acquisition_date": "",
            })
            print(
                f"[{i + 1}/{len(df)}] No NAIP tile found: "
                f"{state} {year} ({lat:.6f}, {lon:.6f})",
                flush=True,
            )
            continue

        for feature in features:
            props = feature.get("properties", {})
            image_index = props.get("system_index")
            timestamp = props.get("system_time_start")
            if not image_index:
                continue

            # Convert milliseconds since epoch to a date string.
            acquisition_date = (
                pd.to_datetime(timestamp, unit="ms", utc=True).date().isoformat()
                if timestamp is not None else ""
            )
            image_index = str(image_index)
            # Include year in the key: system:index values need not be unique
            # across different acquisition years.
            key = f"{year}::{image_index}"
            filename = f"NAIP_{state}_{year}_{safe_name(image_index)}.tif"
            if key not in tiles:
                tiles[key] = {
                    "system_index": image_index,
                    "state": state,
                    "year": year,
                    "filename": filename,
                    "acquisition_date": acquisition_date,
                }

            manifest_rows.append({
                "source_csv_row": int(row["source_csv_row"]),
                "state": row["state"],
                "year": year,
                "lat": lat,
                "lon": lon,
                "tile_system_index": key,
                "tile_filename": tiles[key]["filename"],
                "status": "QUEUED",
                "acquisition_date": acquisition_date,
            })

        print(
            f"[{i + 1}/{len(df)}] Found {len(features)} tile(s) for "
            f"{state} {year} ({lat:.6f}, {lon:.6f})",
            flush=True,
        )

    manifest_path = out_dir / "naip_coordinate_manifest.csv"
    manifest = pd.DataFrame(manifest_rows)

    if not tiles:
        manifest.to_csv(manifest_path, index=False)
        print(f"No tiles to download. Manifest saved to {manifest_path}", flush=True)
        return

    print(f"\nFound {len(tiles)} unique NAIP tiles for {len(df)} records.", flush=True)

    # Download one image at a time for simpler retry/resume behavior.
    for n, tile in enumerate(tiles.values(), start=1):
        output_path = out_dir / tile["filename"]
        if output_path.exists() and output_path.stat().st_size > 0:
            print(f"[{n}/{len(tiles)}] SKIP existing: {output_path.name}", flush=True)
            continue

        image = (
            collection
            .filter(ee.Filter.eq("system:index", tile["system_index"]))
            .filterDate(f"{tile['year']}-01-01", f"{tile['year'] + 1}-01-01")
            .first()
        )

        success = False
        for attempt in range(1, args.max_retries + 1):
            try:
                print(
                    f"[{n}/{len(tiles)}] Downloading {output_path.name} "
                    f"(attempt {attempt}/{args.max_retries})",
                    flush=True,
                )
                geemap.download_ee_image(
                    image,
                    filename=str(output_path),
                    scale=args.scale,
                    region=image.geometry(),
                    resampling="bilinear",
                )
                if output_path.exists() and output_path.stat().st_size > 0:
                    success = True
                    break
                raise RuntimeError("Download returned without creating a non-empty file.")
            except Exception as exc:
                message = str(exc)
                retryable = any(
                    token in message.lower()
                    for token in (
                        "429", "too many requests", "rate", "timed out",
                        "connection reset", "temporarily unavailable",
                        "internal error", "503", "502"
                    )
                )
                if attempt >= args.max_retries or not retryable:
                    print(f"FAILED {output_path.name}: {exc}", flush=True)
                    break
                wait = min(300, int(15 * (1.8 ** attempt) + random.uniform(0, 15)))
                print(f"Temporary download error; waiting {wait}s: {exc}", flush=True)
                time.sleep(wait)

        tile["download_status"] = "DOWNLOADED" if success else (
            "EXISTS" if output_path.exists() and output_path.stat().st_size > 0 else "FAILED"
        )
        if args.pause > 0:
            time.sleep(args.pause)

    # Update manifest with final download status for each tile.
    status_by_tile = {
        f"{t['year']}::{t['system_index']}": t.get("download_status", "NOT_ATTEMPTED")
        for t in tiles.values()
    }
    if not manifest.empty:
        manifest["status"] = manifest.apply(
            lambda r: status_by_tile.get(
                f"{int(r['year'])}::{r['tile_system_index']}", r["status"]
            ) if r["tile_system_index"] else r["status"],
            axis=1,
        )
    manifest.to_csv(manifest_path, index=False)

    tile_report_path = out_dir / "naip_tile_download_report.csv"
    pd.DataFrame(tiles.values()).to_csv(tile_report_path, index=False)

    print("\nFinished.", flush=True)
    print(f"Tile files and reports: {out_dir}", flush=True)
    print(f"Point-to-tile manifest: {manifest_path}", flush=True)
    print(f"Unique tile report: {tile_report_path}", flush=True)


if __name__ == "__main__":
    main()
