#!/usr/bin/env python3
"""
Step 1b (alternative to steps 00-3) - Build a state-year's manifest from NAIP tiles you already have.

Use this when the imagery is already on disk (e.g. NAIP downloaded from Earth Engine, USDA or a
colleague) instead of downloading it from Planetary Computer. It writes the same files steps 1-3
write, so steps 5 onward run unchanged:

    <root>/<ST>_<YEAR>/manifest.csv          one row per usable tile, download=True, source=local
    <root>/<ST>_<YEAR>/manifest_meta.txt     what was scanned and with which options
    <root>/<ST>_<YEAR>/tiles/<system_index>.tif   symbolic links to your files (nothing is copied)
    <root>/<ST>_<YEAR>/manifest_rejected.csv tiles left out, with the reason

Tile requirements (the models were trained on NAIP resampled to 1 m, point-sampled bilinear):
  * GeoTIFF, 4 bands in the order Red, Green, Blue, NIR, uint8 (0-255), 1 m pixels (+-1%), any
    projected CRS (NAIP's UTM zone is fine). Other resolutions: resample to 1 m first (bilinear).
  * One file per NAIP DOQQ, named the NAIP way: m_<7-digit quad>_<ne|nw|se|sw>_<UTM zone>_<res>_<YYYYMMDD>
    (e.g. m_4111701_ne_11_060_20220825.tif; a state prefix such as or_m_... is dropped). Step 6
    computes each tile's quarter-quad cell from this name to count trees in overlapping image edges
    only once, step 7 takes the flight date from it, and step 12 (Landsat) needs both.
    Files with other names are rejected (support for arbitrary tiles is not implemented yet).
  * The flight date (YYYYMMDD in the name) can be overridden with --dates, a CSV with columns
    file,acq_date (file name with or without .tif; date YYYY-MM-DD).
ST is a 2-letter label (normally the state; steps 9-10 merge and clip by state) and YEAR the NAIP year.
The NLCD forest filter of step 1 is not applied: every valid tile is used.

Run through submit.sh, which then chains steps 5 -> 6 -> 7:
    ./submit.sh local ST YEAR /path/to/tiles [--dates dates.csv] [--recursive]
"""
import argparse
import csv
import datetime as dt
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_common as pc  # noqa: E402

NAIP_NAME = re.compile(r"^(?:[a-z]{2}_)?(m_\d{7}_(?:ne|nw|se|sw)_\d{1,2}_\d{1,3}_(\d{8}))", re.IGNORECASE)
MANIFEST_FIELDS = ["tile_id", "system_index", "item_id", "acq_date", "days_from_peak", "gsd",
                   "forest_px", "forest_frac", "download", "note", "href", "source"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles_dir", required=True, help="Folder with your GeoTIFF tiles")
    ap.add_argument("--state", required=True, help="2-letter label, normally the state")
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--dates", default="", help="CSV file,acq_date overriding the date in the names")
    ap.add_argument("--recursive", action="store_true", help="Also look in subfolders")
    ap.add_argument("--overwrite", action="store_true", help="Replace an existing manifest and links")
    a = ap.parse_args()
    st = a.state.upper()
    if not re.fullmatch(r"[A-Z]{2}", st):
        sys.exit(f"--state must be 2 letters: {a.state}")
    src_dir = os.path.abspath(os.path.expanduser(a.tiles_dir))
    pattern = os.path.join(src_dir, "**", "*.tif") if a.recursive else os.path.join(src_dir, "*.tif")
    files = sorted(f for f in glob.glob(pattern, recursive=a.recursive) if not f.endswith(".part.tif"))
    if not files:
        sys.exit(f"No .tif files in {src_dir}{' (recursive)' if a.recursive else ''}")

    p = pc.paths(a.root, st, a.year)
    if os.path.exists(p["manifest"]) and not a.overwrite:
        sys.exit(f"Manifest already exists: {p['manifest']} (use --overwrite to replace it)")
    os.makedirs(p["tiles"], exist_ok=True)

    dates = {}
    if a.dates:
        with open(a.dates, newline="") as f:
            for r in csv.DictReader(f):
                dates[os.path.basename(r["file"]).removesuffix(".tif")] = r["acq_date"].strip()

    import rasterio
    rows, rejected, seen = [], [], {}
    for i, f in enumerate(files):
        stem = os.path.basename(f)[:-4]
        m = NAIP_NAME.match(stem)
        if not m:
            rejected.append((f, "name is not a NAIP DOQQ name (m_<quad>_<qq>_<zone>_<res>_<YYYYMMDD>)"))
            continue
        sid = m.group(1)
        if sid in seen:
            rejected.append((f, f"same tile as {seen[sid]}"))
            continue
        acq = dates.get(stem) or dates.get(sid) or ""
        if not acq:
            try:
                acq = dt.datetime.strptime(m.group(2), "%Y%m%d").date().isoformat()
            except ValueError:
                rejected.append((f, f"bad date {m.group(2)} in the name (give it with --dates)"))
                continue
        if not acq.startswith(str(a.year)):
            print(f"  note: {stem} was flown {acq}, not in {a.year}", flush=True)
        ok, info = pc.validate_tif(f, expected_scale=1.0)
        if ok and info["bands"] != 4:
            ok, info["message"] = False, f"{info['bands']} bands; the models need 4 (R, G, B, NIR)"
        if not ok:
            rejected.append((f, info["message"]))
            continue
        with rasterio.open(f) as src:
            gsd = round(abs(src.transform.a), 3)
            if src.crs is None or not src.crs.is_projected:
                rejected.append((f, "no projected CRS"))
                continue
        link = pc.tile_path(p["tiles"], sid)
        if os.path.lexists(link):
            if os.path.realpath(link) != os.path.realpath(f):
                if not a.overwrite:
                    sys.exit(f"{link} exists and points elsewhere (use --overwrite)")
                os.remove(link)
        if not os.path.lexists(link):
            os.symlink(f, link)
        seen[sid] = f
        rows.append({"tile_id": pc.quarter_quad_id(sid), "system_index": sid, "item_id": stem, "acq_date": acq,
                     "days_from_peak": "", "gsd": gsd, "forest_px": "", "forest_frac": "", "download": True,
                     "note": "local tile" + (" (NIR-only zeros)" if "NIR-only" in info["message"] else ""),
                     "href": f, "source": "local"})
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(files)} checked", flush=True)

    if not rows:
        sys.exit(f"No usable tiles ({len(rejected)} rejected); first reasons: "
                 + "; ".join(f"{os.path.basename(f)}: {r}" for f, r in rejected[:5]))
    with open(p["manifest"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(p["base"], "manifest_rejected.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "reason"])
        w.writerows(rejected)
    with open(p["meta"], "w") as f:
        f.write(f"created {pc.now_utc()} by 01b_manifest_from_tiles.py\n"
                f"tiles_dir {src_dir} (recursive {a.recursive}); dates {a.dates or 'from the names'}\n"
                f"{len(files)} files, {len(rows)} usable, {len(rejected)} rejected\n")
    print(f"{st} {a.year}: {len(rows)} usable tiles of {len(files)} -> {p['manifest']}; links in {p['tiles']}")
    if rejected:
        print(f"{len(rejected)} rejected (see manifest_rejected.csv), e.g.:")
        for f, r in rejected[:10]:
            print(f"  {os.path.basename(f)}: {r}")


if __name__ == "__main__":
    main()
