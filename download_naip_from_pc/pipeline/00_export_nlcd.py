#!/usr/bin/env python3
"""
One-time export of NLCD 2008 rasters for a state, from Earth Engine.

The original (non-annual) NLCD 2008 is no longer downloadable from USGS/MRLC,
but Earth Engine still hosts it, and it is the exact image the EE pipeline
uses. This exports it once per state (state boundary + 10 km, so tiles that
cross the border are fully covered), on NLCD's own 30 m grid:
  --product forest (default)  _reference/nlcd2008_forest/<ST>.tif
        2 = forest (classes 41/42/43/90), 1 = other land cover, 0 = no data  (manifest, forest_frac)
  --product landcover         _reference/nlcd2008_landcover/<ST>.tif
        the NLCD class codes themselves (11 open water, 21-24 developed, 41-43 forest, 90/95
        wetlands, ...), 0 = no data  (water_frac and other land-cover masks, step 13)
  --product landcover --nlcd_year YEAR   (YEAR != 2008) the Annual NLCD Collection 1 land cover of
        that year (1985-; same class codes; Earth Engine community-catalog mirror of USGS,
        pc.NLCD_ANNUAL) -> _reference/nlcd<YEAR>_landcover/<ST>.tif, e.g. 1985, the oldest
After this, the PC pipeline never contacts Earth Engine.

    ./submit.sh nlcd CO OR WA                  (forest)
    ./submit.sh nlcd --landcover CO OR WA      (land-cover classes)

Runs with the EE pipeline's environment (envs/naip), read-only. Cost is a few
EECU-minutes per state.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_common as pc  # noqa: E402

# Earth Engine credentials: EE_PROJECT, EE_SERVICE_ACCOUNT, EE_KEY in pipeline_config.local.sh
SERVICE_ACCOUNT = os.environ.get("EE_SERVICE_ACCOUNT", "")
EE_PROJECT = os.environ.get("EE_PROJECT", "")
DEFAULT_KEY = os.path.expanduser(os.environ.get("EE_KEY", ""))
BUFFER_M = 10_000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("states", nargs="+")
    ap.add_argument("--product", choices=["forest", "landcover"], default="forest")
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--key_path", default=DEFAULT_KEY)
    ap.add_argument("--max_requests", type=int, default=8, help="Concurrent EE requests (project limit 40)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--nlcd_year", type=int, default=2008,
                    help="2008 = original NLCD 2008; other years = Annual NLCD (landcover product only)")
    a = ap.parse_args()
    if a.nlcd_year != 2008 and a.product != "landcover":
        sys.exit("--nlcd_year other than 2008 is only for --product landcover")

    if not (SERVICE_ACCOUNT and EE_PROJECT and a.key_path):
        sys.exit("Set EE_PROJECT, EE_SERVICE_ACCOUNT and EE_KEY in pipeline_config.local.sh (Earth Engine credentials)")
    import ee
    import geemap
    ee.Initialize(ee.ServiceAccountCredentials(SERVICE_ACCOUNT, a.key_path), project=EE_PROJECT)

    if a.nlcd_year == 2008:
        nlcd = ee.Image(pc.NLCD_IMAGE).select("landcover")
    else:
        col = ee.ImageCollection(pc.NLCD_ANNUAL).filter(ee.Filter.eq("year", a.nlcd_year))
        if col.size().getInfo() != 1:
            sys.exit(f"Annual NLCD {a.nlcd_year} not found in {pc.NLCD_ANNUAL}")
        nlcd = col.first().select(0).rename("landcover")
        print(f"Annual NLCD land cover {a.nlcd_year}: {col.first().get('system:index').getInfo()}", flush=True)
    proj = nlcd.projection().getInfo()
    crs = proj.get("crs") or proj.get("wkt")
    if a.product == "forest":
        img = (nlcd.remap(pc.FOREST_CLASSES, [pc.MASK_FOREST] * len(pc.FOREST_CLASSES), pc.MASK_OTHER)
               .toUint8().rename("forest"))         # pixels outside NLCD stay masked -> written as 0
        path_of = pc.mask_path
    else:
        img = nlcd.toUint8().rename("landcover")    # class codes; outside NLCD masked -> 0
        path_of = lambda root, st: pc.landcover_path(root, st, a.nlcd_year)

    for st in [s.upper() for s in a.states]:
        if st in pc.NON_CONUS:
            print(f"{st}: outside CONUS, NLCD not available; skipped", flush=True)
            continue
        out = path_of(a.root, st)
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
        print(f"{st}: exporting NLCD {a.nlcd_year} {a.product} -> {out}", flush=True)
        geemap.download_ee_image(img, filename=tmp, region=region, crs=crs,
                                 crs_transform=proj["transform"], dtype="uint8",
                                 overwrite=True, max_requests=a.max_requests)
        import numpy as np
        import rasterio
        with rasterio.open(tmp) as src:
            arr = src.read(1)
            vals, counts = np.unique(arr, return_counts=True)
            summary = dict(zip(vals.tolist(), counts.tolist()))
            print(f"  {src.width} x {src.height} px, res {src.res}, values {summary}", flush=True)
            if a.product == "forest" and pc.MASK_FOREST not in summary:
                sys.exit(f"{st}: exported mask has no forest pixels; refusing to keep it")
            if a.product == "landcover" and not any(v in summary for v in pc.FOREST_CLASSES):
                sys.exit(f"{st}: exported land cover has no forest classes; refusing to keep it")
        os.replace(tmp, out)
        print(f"  saved {out} ({os.path.getsize(out) / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
