#!/usr/bin/env python3
"""
Estimate Earth Engine compute (EECU-seconds) per downloaded NAIP tile.

geedim downloads a tile as ~120 computePixels requests in background threads,
which Earth Engine's (thread-local) profiling hook cannot see. This probe
reproduces the same request - the tile resampled bilinearly to --scale m in its
own CRS, uint8 - for a few geedim-sized pieces in the main thread with profiling
on, then scales to a whole tile by pixel count.

    python 05_eecu_probe.py --tile CO 2021 m_3610201_ne_13_060_20210708 [--tile ...]

Downloads only a few MB per tile; run it through sbatch.
"""

import argparse
import io
import time
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import naip_common as nc  # noqa: E402

PIECE = 620        # px; geedim splits a ~6120 x 7458 px 1 m tile into ~120 pieces of about this size


def parse_eecu(text):
    """Sum the EECU-s column of Earth Engine's profile table."""
    total, header = 0.0, None
    for line in text.splitlines():
        cols = re.split(r"\s{2,}", line.strip())
        if header is None and any("EECU" in c for c in cols):
            header = next(i for i, c in enumerate(cols) if "EECU" in c)
            continue
        if header is not None and len(cols) > header:
            try:
                total += float(cols[header])
            except ValueError:
                pass
    return total


def fetch_profiles(ee, ids, tries=8):
    """Profiles are saved asynchronously; 'Profile not found' right after a request is normal."""
    get_profiles = ee.ApiFunction.lookup("Profile.getProfiles").call
    for attempt in range(1, tries + 1):
        try:
            return get_profiles(ids=ids).getInfo()
        except Exception as e:
            if attempt == tries:
                raise
            time.sleep(5 * attempt)


def probe(ee, sid, scale, pieces):
    img = ee.Image(f"{nc.NAIP_COLLECTION}/{sid}")
    proj = img.select(0).projection().getInfo()
    t = proj["transform"]                 # [sx, 0, x0, 0, sy, y0] of the native grid
    native = abs(t[0])
    x0, y0 = t[2], t[5]
    w_m = img.select(0).getInfo()["bands"][0]["dimensions"][0] * native
    h_m = img.select(0).getInfo()["bands"][0]["dimensions"][1] * native
    full_px = (w_m / scale) * (h_m / scale)
    expr = img.resample("bilinear").toUint8()
    # pieces spread over the interior of the tile
    offs = [((i + 1) / (pieces + 1)) for i in range(pieces)]
    ids = []
    t0 = time.time()
    with ee.data.profiling(ids.append):
        for f in offs:
            ox, oy = f * (w_m - PIECE * scale), f * (h_m - PIECE * scale)
            ee.data.computePixels({
                "expression": expr,
                "fileFormat": "NUMPY_NDARRAY",
                "grid": {
                    "dimensions": {"width": PIECE, "height": PIECE},
                    "affineTransform": {"scaleX": scale, "shearX": 0, "translateX": x0 + ox,
                                        "shearY": 0, "scaleY": -scale, "translateY": y0 - oy},
                    "crsCode": proj["crs"],
                },
            })
    secs = (time.time() - t0) / pieces          # wall seconds per piece request
    text = fetch_profiles(ee, ids)
    eecu = parse_eecu(text)
    per_px = eecu / (pieces * PIECE * PIECE)
    return native, eecu, per_px * full_px, full_px, secs, text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", nargs=3, action="append", metavar=("ST", "YEAR", "SYSTEM_INDEX"), required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--pieces", type=int, default=6)
    ap.add_argument("--key_path", default=nc.DEFAULT_KEY_PATH)
    ap.add_argument("--show_profile", action="store_true")
    a = ap.parse_args()
    ee = nc.init_ee(a.key_path)
    print(f"{'state-year':<10} {'native':>7} {'probe EECU-s':>12} {'EECU-s/tile':>12} {'s/piece':>8}  tile")
    for st, yr, sid in a.tile:
        try:
            native, eecu, per_tile, full_px, secs, text = probe(ee, sid, a.scale, a.pieces)
        except Exception as e:
            print(f"{st}_{yr:<7} probe failed: {type(e).__name__}: {str(e)[:150]}  {sid}", flush=True)
            continue
        print(f"{st}_{yr:<7} {native:>6.2f}m {eecu:>12.2f} {per_tile:>12.1f} {secs:>8.2f}  {sid}", flush=True)
        if a.show_profile:
            print(text)


if __name__ == "__main__":
    main()
