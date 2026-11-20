#!/usr/bin/env python3
"""
Download the newest Census state boundaries for the states in targets.csv and merge them.

States: every state listed in the PC targets file (default: targets.csv beside this
script; same tolerant parsing as submit.sh: "ST,YEAR" lines, '#' comments, quotes).
Each state is taken once, whatever the number of years listed for it.

Source: Census cartographic boundary file cb_<year>_us_state_<res>.zip (default 500k),
the newest <year> published (found by checking from this year backwards). Cartographic
boundaries are clipped to the shoreline, so coastal states (CA, OR, WA) do not include
ocean; --source tiger uses the TIGER/Line legal boundaries (tl_<year>_us_state), which do.
All states come from that one national file, so they share one year and edition.

Outputs in --out_dir (default /scratch/rxv7nr/naip_pc/_reference/state_boundaries):
  <stem>.shp            one polygon per state (STATEFP, STUSPS, NAME, cb_year), NAD83 (EPSG:4269)
  <stem>_5070.shp       the same in EPSG:5070 (the hectare grid's CRS)
  <stem>_dissolved_5070.shp   all states merged into one outline, EPSG:5070
  <stem>.txt            source URL, year, states, download time
where <stem> = target_states_<source><year>. The downloaded zip is kept in --out_dir/_downloads.
Existing outputs are not overwritten unless --overwrite.
Run through sbatch: jobs/state_boundaries.sbatch, or ./submit.sh boundaries (a small download;
Rivanna rule: no downloads on the login node).
"""
import argparse
import datetime as dt
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
UA = {"User-Agent": "naip-dead-tree-pipeline/1.0 (research script)"}
URLS = {
    "cb": "https://www2.census.gov/geo/tiger/GENZ{y}/shp/cb_{y}_us_state_{res}.zip",
    "tiger": "https://www2.census.gov/geo/tiger/TIGER{y}/STATE/tl_{y}_us_state.zip",
}


def read_targets(path):
    states = []
    for ln, line in enumerate(open(path, encoding="utf-8-sig"), 1):
        line = line.replace("\r", "").replace('"', "").split("#", 1)[0].strip().rstrip(",")
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if [p.lower() for p in parts] == ["state", "year"]:   # header row
            continue
        if len(parts) != 2 or len(parts[0]) != 2 or not parts[0].isalpha() or not parts[1].isdigit():
            sys.exit(f"{path}:{ln}: expected 'ST,YEAR', got {line!r}")
        if parts[0].upper() not in states:
            states.append(parts[0].upper())
    if not states:
        sys.exit(f"No states in {path}")
    return states


def exists(url):
    """True if the URL serves a zip. Census answers missing files with an HTML page and
    status 200 (not 404), so the content type is checked, not just the status."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=30) as r:
            return r.status == 200 and "zip" in r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def newest(source, res, back=12):
    this_year = dt.date.today().year
    for y in range(this_year, this_year - back, -1):
        url = URLS[source].format(y=y, res=res)
        if exists(url):
            return y, url
    sys.exit(f"No {source} state file found for {this_year - back + 1}-{this_year}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", default=os.path.join(HERE, "targets.csv"))
    ap.add_argument("--out_dir", default="/scratch/rxv7nr/naip_pc/_reference/state_boundaries")
    ap.add_argument("--source", choices=["cb", "tiger"], default="cb")
    ap.add_argument("--resolution", choices=["500k", "5m", "20m"], default="500k", help="cb only")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import geopandas as gpd

    states = read_targets(a.targets)
    print(f"States in {a.targets}: {', '.join(states)}", flush=True)
    year, url = newest(a.source, a.resolution)
    print(f"Newest {a.source} state file: {year} ({url})", flush=True)

    stem = os.path.join(a.out_dir, f"target_states_{a.source}{year}")
    outs = [stem + ".shp", stem + "_5070.shp", stem + "_dissolved_5070.shp"]
    if not a.overwrite and any(os.path.exists(p) for p in outs):
        sys.exit(f"Outputs exist ({stem}*); use --overwrite to replace them.")
    dl = os.path.join(a.out_dir, "_downloads")
    os.makedirs(dl, exist_ok=True)
    zpath = os.path.join(dl, os.path.basename(url))
    if not os.path.exists(zpath):
        tmp = zpath + ".part"
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        with open(tmp, "rb") as f:
            if f.read(4) != b"PK\x03\x04":
                os.remove(tmp)
                sys.exit(f"Download from {url} is not a zip file (server error page?)")
        os.replace(tmp, zpath)
    print(f"Zip: {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)", flush=True)

    g = gpd.read_file(f"zip://{zpath}")
    missing = sorted(set(states) - set(g["STUSPS"]))
    if missing:
        sys.exit(f"Not in the Census file: {missing}")
    g = g[g["STUSPS"].isin(states)][["STATEFP", "STUSPS", "NAME", "geometry"]].copy()
    g["cb_year"] = year
    g = g.sort_values("STUSPS").reset_index(drop=True)
    print(f"Kept {len(g)} states; CRS {g.crs}", flush=True)

    g.to_file(outs[0])
    g5070 = g.to_crs(5070)
    g5070.to_file(outs[1])
    d = gpd.GeoDataFrame({"states": [",".join(g["STUSPS"])], "n_states": [len(g)], "cb_year": [year]},
                         geometry=[g5070.union_all() if hasattr(g5070, "union_all") else g5070.unary_union],
                         crs=g5070.crs)
    d.to_file(outs[2])
    area = g5070.area / 1e10   # million ha
    with open(stem + ".txt", "w") as f:
        f.write(f"source: {url}\nyear: {year}\nedition: {a.source} {a.resolution if a.source == 'cb' else ''}\n"
                f"states: {', '.join(g['STUSPS'])}\ntargets: {a.targets}\n"
                f"downloaded: {dt.datetime.now().isoformat(timespec='seconds')}\n")
    for st, ar in zip(g["STUSPS"], area):
        print(f"  {st}: {ar:6.2f} million ha", flush=True)
    print("Wrote:\n  " + "\n  ".join(outs + [stem + ".txt"]), flush=True)


if __name__ == "__main__":
    main()
