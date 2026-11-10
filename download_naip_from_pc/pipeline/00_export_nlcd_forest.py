#!/usr/bin/env python3
"""
One-time export of the NLCD 2008 forest mask for a state, from Earth Engine.

The original (non-annual) NLCD 2008 is no longer downloadable from USGS/MRLC,
but Earth Engine still hosts it, and it is the exact image the EE pipeline
uses. This exports it once per state (state boundary + 10 km, so tiles that
cross the border are fully covered), on NLCD's own 30 m grid:
    2 = forest (classes 41/42/43/90), 1 = other land cover, 0 = no data
After this, the PC pipeline never contacts Earth Engine.

    ./submit.sh nlcd CO OR WA

Runs with the EE pipeline's environment (envs/naip), read-only. Cost is a few
EECU-minutes per state.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_common as pc  # noqa: E402

SERVICE_ACCOUNT = "hpc-access@naip-dead-trees.iam.gserviceaccount.com"
EE_PROJECT = "naip-dead-trees"
DEFAULT_KEY = os.path.expanduser(
    "~/download-and-count-dead-trees/download_naip_from_gee/keys/naip-dead-trees-aa5ecf5f7939.json")
BUFFER_M = 10_000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("states", nargs="+")
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--key_path", default=DEFAULT_KEY)
    ap.add_argument("--max_requests", type=int, default=8, help="Concurrent EE requests (project limit 40)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import ee
    import geemap
    ee.Initialize(ee.ServiceAccountCredentials(SERVICE_ACCOUNT, a.key_path), project=EE_PROJECT)

    nlcd = ee.Image(pc.NLCD_IMAGE).select("landcover")
    proj = nlcd.projection().getInfo()
    crs = proj.get("crs") or proj.get("wkt")
    forest = (nlcd.remap(pc.FOREST_CLASSES, [pc.MASK_FOREST] * len(pc.FOREST_CLASSES), pc.MASK_OTHER)
              .toUint8().rename("forest"))          # pixels outside NLCD stay masked -> written as 0

    for st in [s.upper() for s in a.states]:
        if st in pc.NON_CONUS:
            print(f"{st}: outside CONUS, NLCD 2008 not available; skipped", flush=True)
            continue
        out = pc.mask_path(a.root, st)
        if os.path.exists(out) and not a.overwrite:
            print(f"{st}: mask exists ({out}); skipped", flush=True)
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        states = ee.FeatureCollection("TIGER/2018/States").filter(ee.Filter.eq("STUSPS", st))
        if states.size().getInfo() != 1:
            print(f"{st}: not found in TIGER/2018/States; skipped", flush=True)
            continue
        # Compute the buffered bounding box once and pass plain coordinates. Passing the
        # buffer expression itself made Earth Engine recompute a buffer of the full state
        # outline for every download piece (~48 s/piece for Idaho vs ~1 s).
        bbox = (states.geometry().bounds(maxError=100)
                .buffer(BUFFER_M, maxError=100).bounds(maxError=100).getInfo())
        region = ee.Geometry.Polygon(bbox["coordinates"], proj="EPSG:4326", geodesic=False)
        tmp = out + ".part.tif"
        print(f"{st}: exporting NLCD 2008 forest mask -> {out}", flush=True)
        geemap.download_ee_image(forest, filename=tmp, region=region, crs=crs,
                                 crs_transform=proj["transform"], dtype="uint8",
                                 overwrite=True, max_requests=a.max_requests)
        import numpy as np
        import rasterio
        with rasterio.open(tmp) as src:
            arr = src.read(1)
            vals, counts = np.unique(arr, return_counts=True)
            summary = dict(zip(vals.tolist(), counts.tolist()))
            print(f"  {src.width} x {src.height} px, res {src.res}, values {summary}", flush=True)
            if pc.MASK_FOREST not in summary:
                sys.exit(f"{st}: exported mask has no forest pixels; refusing to keep it")
        os.replace(tmp, out)
        print(f"  saved {out} ({os.path.getsize(out) / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
