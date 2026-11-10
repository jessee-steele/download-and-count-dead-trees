#!/usr/bin/env python3
"""
List the years NAIP imagery exists for one or more states, with image count,
bands and native resolution per year, so targets.csv only names real state-years.

    ./submit.sh years CO UT NM

Metadata-only Earth Engine queries (seconds); safe to run on the login node.
Counts are images intersecting the state (includes neighbours' border tiles,
before the manifest's one-per-quarter-quad and forest filtering).
"""

import argparse
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import naip_common as nc  # noqa: E402


def years_for_state(ee, state):
    states = ee.FeatureCollection(nc.STATES_COLLECTION).filter(ee.Filter.eq("STUSPS", state))
    geom = states.geometry()
    coll = ee.ImageCollection(nc.NAIP_COLLECTION).filterBounds(geom)
    if states.size().getInfo() == 0:
        return {"found": 0, "years": []}
    # One small query per year: a single query over every year can exceed
    # Earth Engine's per-request memory limit for large states.
    times = coll.aggregate_array("system:time_start").getInfo()
    years = sorted({datetime.fromtimestamp(t / 1000, timezone.utc).year for t in times})

    def summarize(y):
        start = ee.Date.fromYMD(y, 1, 1)
        sub = coll.filterDate(start, start.advance(1, "year"))
        first = ee.Image(sub.first())
        return ee.Dictionary({
            "year": y,
            "images": sub.size(),
            "bands": first.bandNames(),
            "res_m": first.select(0).projection().nominalScale(),
            "first": ee.Date(sub.aggregate_min("system:time_start")).format("YYYY-MM-dd"),
            "last": ee.Date(sub.aggregate_max("system:time_start")).format("YYYY-MM-dd"),
        })

    out = []
    for y in years:
        r = summarize(y).getInfo()
        if r["images"]:
            out.append(r)
    return {"found": 1, "years": out}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("states", nargs="+", help="Two-letter state codes")
    p.add_argument("--key_path", default=nc.DEFAULT_KEY_PATH)
    a = p.parse_args()

    ee = nc.init_ee(a.key_path)
    for st in [s.upper() for s in a.states]:
        info = years_for_state(ee, st)
        if not info["found"]:
            print(f"\n{st}: not a state code in {nc.STATES_COLLECTION}")
            continue
        note = "  (outside CONUS: NLCD forest manifest not possible)" if st in nc.NON_CONUS else ""
        print(f"\n{st}{note}")
        print(f"  {'year':<6}{'images':>8}  {'native res':>10}  {'bands':<7}{'flown':<26}notes")
        biggest = max((r["images"] for r in info["years"]), default=0)
        for r in info["years"]:
            bands = "".join(b[0] for b in r["bands"])
            notes = []
            # A state's own flight covers the whole state; years with a small fraction of
            # that are neighbouring states' flights over border quarter-quads.
            if r["images"] < 0.25 * biggest:
                notes.append("border tiles only (not this state's flight)")
            if sorted(r["bands"]) != sorted(["R", "G", "B", "N"]):
                notes.append(f"not RGBN ({bands})")
            if r["last"][5:7] == "12":
                notes.append("flight ran into December; check next year for the rest")
            if r["first"][5:7] in ("01", "02"):
                notes.append("starts Jan/Feb: likely the end of last year's flight")
            print(f"  {r['year']:<6}{r['images']:>8}  {r['res_m']:>8.2f} m  {bands:<7}"
                  f"{r['first']} to {r['last']}  {'; '.join(notes)}")
        print("  Years with no notes are full RGBN flights of this state: good targets.csv entries.")


if __name__ == "__main__":
    main()
