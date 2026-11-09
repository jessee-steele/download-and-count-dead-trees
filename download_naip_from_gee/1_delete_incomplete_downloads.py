#!/usr/bin/env python3
"""
Delete NAIP TIFFs if:
  (1) Any band has >3% NoData while other bands are valid, OR
  (2) File size < 50 MB.
Keep tiles that are either fully valid or uniformly NoData.
Records deleted base filenames to a log file.
"""

import os
from glob import glob
from datetime import datetime
import rasterio
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
from rasterio.errors import NodataShadowWarning

# === Settings ===
NAIP_DIR = "/scratch/apm5rt/NAIP_1m"
SIZE_MB_THRESHOLD = 50          # delete if smaller than 50 MB
NODATA_FRAC_THRESHOLD = 0.03    # delete if >3% NoData while others valid
UNIFORM_TOLERANCE = 0.02        # consider uniform if all bands within ±2%
MAX_WORKERS = max(1, os.cpu_count() - 1)
DRY_RUN = False                  # ⚙️ set False to actually delete files
OUT_TXT = f"deleted_inconsistent_or_small_{datetime.now():%Y%m%d_%H%M%S}.txt"


def check_tif(tif):
    """Return (filename, should_delete, reason, band_fractions_or_None)."""
    try:
        # Quick file size check first (fast)
        size_mb = os.path.getsize(tif) / (1024 * 1024)
        if size_mb < SIZE_MB_THRESHOLD:
            return tif, True, f"small ({size_mb:.1f} MB)", None

        # Now open and inspect NoData consistency
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NodataShadowWarning)
            with rasterio.open(tif) as src:
                fracs = [
                    1 - np.count_nonzero(src.read_masks(i + 1)) / src.read_masks(i + 1).size
                    for i in range(src.count)
                ]

        max_f, min_f = max(fracs), min(fracs)

        # Uniform condition → keep
        if (max_f - min_f) < UNIFORM_TOLERANCE:
            return tif, False, None, fracs

        # Mixed case: one band NoData > threshold while others are valid → delete
        if any(f > NODATA_FRAC_THRESHOLD for f in fracs) and any(f <= NODATA_FRAC_THRESHOLD for f in fracs):
            return tif, True, "inconsistent NoData", fracs

        return tif, False, None, fracs  # keep

    except Exception:
        # Unreadable or corrupted → delete
        return tif, True, "corrupted/unreadable", None


def main():
    print(f"🔍 Scanning {NAIP_DIR} for TIFFs <{SIZE_MB_THRESHOLD} MB or inconsistent NoData coverage (> {NODATA_FRAC_THRESHOLD*100:.0f}%)...")
    tifs = glob(os.path.join(NAIP_DIR, "**", "*.tif"), recursive=True)
    print(f"🗂️ Found {len(tifs)} TIFF files total.")
    if not tifs:
        return

    deleted_basenames = set()
    deleted_count = 0

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(check_tif, tif): tif for tif in tifs}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Checking TIFFs"):
            tif, should_delete, reason, fracs = future.result()
            if should_delete:
                base = os.path.splitext(os.path.basename(tif))[0]
                deleted_basenames.add(base)
                deleted_count += 1

                if reason == "inconsistent NoData" and fracs:
                    print(f"🚫 {base} — {reason}, NoData% per band: {[round(f*100,2) for f in fracs]}")
                else:
                    print(f"❌ {base} — {reason}")

                if not DRY_RUN:
                    try:
                        os.remove(tif)
                    except Exception as e:
                        print(f"⚠️ Error deleting {tif}: {e}")

    # Save log
    with open(OUT_TXT, "w") as f:
        for name in sorted(deleted_basenames):
            f.write(name + "\n")

    print(f"\n✅ {'Would delete' if DRY_RUN else 'Deleted'} {deleted_count} TIFFs (<{SIZE_MB_THRESHOLD} MB or inconsistent).")
    print(f"📝 Log saved to: {OUT_TXT}")


if __name__ == "__main__":
    main()
