#!/usr/bin/env python3
"""
List the years Planetary Computer has NAIP for one or more states, with item
count, native resolution(s) and flight dates per year.

    ./submit.sh years CO UT NM

Metadata-only STAC queries; safe on the login node. PC items are tagged with
the state whose flight they belong to, so counts are that state's own flight
(no neighbouring-state border tiles). PC NAIP starts in 2010.
"""

import argparse
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_common as pc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("states", nargs="+", help="Two-letter state codes")
    a = ap.parse_args()

    import pystac_client
    client = pystac_client.Client.open(pc.STAC_URL)
    for st in [s.upper() for s in a.states]:
        search = client.search(collections=[pc.COLLECTION], query={"naip:state": {"eq": st.lower()}},
                               fields={"include": ["id", "properties.datetime", "properties.gsd",
                                                   "properties.naip:year"],
                                       "exclude": ["assets", "links", "geometry", "bbox"]})
        by_year = defaultdict(list)
        for it in search.items_as_dicts():
            pr = it.get("properties", {})
            by_year[int(pr.get("naip:year"))].append((pr.get("datetime", "")[:10], pr.get("gsd")))
        note = "  (outside CONUS: NLCD forest manifest not possible)" if st in pc.NON_CONUS else ""
        print(f"\n{st}{note}")
        if not by_year:
            print("  no Planetary Computer NAIP items (check the state code)")
            continue
        biggest = max(len(v) for v in by_year.values())
        print(f"  {'year':<6}{'items':>7}  {'native res':<16}{'flown':<26}notes")
        for y in sorted(by_year):
            v = by_year[y]
            dates = sorted(d for d, _ in v if d)
            gsd = Counter(g for _, g in v)
            res = "/".join(f"{g:g} m" for g in sorted(gsd))
            notes = []
            if len(v) < 0.5 * biggest:
                notes.append("partial flight? far fewer items than this state's largest year")
            if dates and dates[-1][5:7] == "12":
                notes.append("flight ran into December")
            print(f"  {y:<6}{len(v):>7}  {res:<16}{dates[0] if dates else '?'} to {dates[-1] if dates else '?'}  "
                  f"{'; '.join(notes)}")


if __name__ == "__main__":
    main()
