#!/usr/bin/env python3
"""
One-off: export MTBS burned-area boundaries (Earth Engine USFS/GTAC/MTBS/burned_area_boundaries/v1,
fires through 2024) intersecting the given states to GeoJSON, for local rasterising (fire exclusion and
the fire-after-mortality analysis, CONSEQUENCES_PLAN.md).

Output: /scratch/rxv7nr/naip_pc/_reference/mtbs/mtbs_perims_<ST>.geojson (EPSG:4326) with properties
Event_ID, Incid_Name, Incid_Type, Ig_Date (ms), year, BurnBndAc. Uses the download_naip_from_gee
environment (no geopandas there: plain json). Cost: feature queries only.
Usage: mtbs_export.py OR CO
"""
import json
import os
import sys
import datetime as dt

sys.path.insert(0, os.path.expanduser("~/download-and-count-dead-trees/download_naip_from_gee/pipeline"))
OUT = "/scratch/rxv7nr/naip_pc/_reference/mtbs"
KEEP = ["Event_ID", "Incid_Name", "Incid_Type", "Ig_Date", "BurnBndAc"]


def main():
    import ee
    import naip_common as nc
    nc.init_ee()
    os.makedirs(OUT, exist_ok=True)
    for st in sys.argv[1:]:
        geom = ee.FeatureCollection("TIGER/2018/States").filter(ee.Filter.eq("STUSPS", st)).geometry()
        fc = (ee.FeatureCollection("USFS/GTAC/MTBS/burned_area_boundaries/v1").filterBounds(geom)
              .select(KEEP).map(lambda f: f.simplify(30)))
        n = fc.size().getInfo()
        feats = []
        for k in range(0, n, 500):
            part = ee.FeatureCollection(fc.toList(500, k)).getInfo()["features"]
            feats.extend(part)
        for f in feats:
            p = f["properties"]
            p["year"] = dt.datetime.utcfromtimestamp(p["Ig_Date"] / 1000).year if p.get("Ig_Date") else None
        out = os.path.join(OUT, f"mtbs_perims_{st}.geojson")
        with open(out, "w") as fh:
            json.dump({"type": "FeatureCollection", "features": feats}, fh)
        yrs = sorted(f["properties"]["year"] for f in feats if f["properties"]["year"])
        print(f"{st}: {len(feats)} MTBS fires {yrs[0]}-{yrs[-1]} -> {out}", flush=True)


if __name__ == "__main__":
    main()
