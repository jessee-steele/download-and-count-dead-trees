"""
Shared helpers for the Planetary Computer (PC) NAIP state-year pipeline.

Mirrors download_naip_from_gee/pipeline/naip_common.py but is a separate copy on
purpose: nothing here is imported by, or changes, the Earth Engine pipeline.

Directory layout for one state-year (root: $NAIP_ROOT from pipeline_config.sh, else /scratch/$USER/naip_pc):
    <root>/<ST>_<YEAR>/
        manifest.csv          every PC NAIP item for the state-year, with NLCD 2008 forest stats
        manifest_meta.txt     parameters used to build the manifest
        tiles/<system_index>.tif          validated 1 m tiles only (renamed into place after validation)
        tiles/<system_index>.part.tif     1 m tile being written (never treated as done)
        tiles/_native/<system_index>.tif  native-resolution download, deleted after resampling
        ledger/chunk_<NNNNN>.csv          append-only status rows, one file per array task
        status.csv / failed_tiles.txt     written by the verify step
    <root>/_reference/nlcd2008_forest/<ST>.tif   one-time NLCD 2008 forest mask per state
"""

import csv
import os
from datetime import datetime, timezone

import numpy as np

# ---- Planetary Computer ------------------------------------------------------
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "naip"
PC_FIRST_YEAR = 2010            # PC's NAIP collection covers 2010 onward

# ---- NLCD 2008 forest mask (exported once from Earth Engine, see 00_export_nlcd.py)
NLCD_IMAGE = "USGS/NLCD_RELEASES/2019_REL/NLCD/2008"   # same image as the EE pipeline
# Annual NLCD Collection 1 land cover (1985-), same class codes; GEE community-catalog mirror of USGS
NLCD_ANNUAL = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"
FOREST_CLASSES = [41, 42, 43, 90]
WATER_CLASSES = [11]           # NLCD Open Water (12 = perennial ice/snow, 95 = emergent wetlands not included)
MASK_FOREST, MASK_OTHER, MASK_NODATA = 2, 1, 0         # values in the exported mask
NON_CONUS = {"AK", "HI", "PR", "VI", "GU", "AS", "MP"}

DEFAULT_ROOT = os.environ.get("NAIP_ROOT") or os.path.join("/scratch", os.environ.get("USER", ""), "naip_pc")


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- Paths -----------------------------------------------------------------
def state_year_dir(root, state, year):
    return os.path.join(root, f"{state.upper()}_{int(year)}")


def paths(root, state, year):
    base = state_year_dir(root, state, year)
    return {
        "base": base,
        "manifest": os.path.join(base, "manifest.csv"),
        "meta": os.path.join(base, "manifest_meta.txt"),
        "tiles": os.path.join(base, "tiles"),
        "native": os.path.join(base, "tiles", "_native"),
        "ledger": os.path.join(base, "ledger"),
        "status": os.path.join(base, "status.csv"),
        "failed": os.path.join(base, "failed_tiles.txt"),
    }


def mask_path(root, state):
    return os.path.join(root, "_reference", "nlcd2008_forest", f"{state.upper()}.tif")


def landcover_dir(root, year=2008):
    return os.path.join(root, "_reference", f"nlcd{year}_landcover")


def landcover_path(root, state, year=2008):
    """Full NLCD land-cover classes (uint8, 0 = no data) on NLCD's 30 m grid; 2008 = the original
    NLCD 2008 release, any other year = Annual NLCD Collection 1 (00_export_nlcd.py --nlcd_year)."""
    return os.path.join(landcover_dir(root, year), f"{state.upper()}.tif")


def tile_path(tiles_dir, system_index):
    return os.path.join(tiles_dir, f"{system_index}.tif")


def part_path(tiles_dir, system_index):
    return os.path.join(tiles_dir, f"{system_index}.part.tif")


def quarter_quad_id(system_index):
    """'m_3910661_sw_13_1_20150911' -> 'm_3910661_sw' (the fixed DOQQ footprint)."""
    return "_".join(str(system_index).split("_")[:3])


def system_index_from_item_id(item_id):
    """PC item 'co_m_3910319_ne_13_060_20211013' -> 'm_3910319_ne_13_060_20211013'
    (the same name the EE pipeline uses, so tiles from either pipeline look alike)."""
    head, _, rest = str(item_id).partition("_")
    return rest if len(head) == 2 and rest.startswith("m_") else str(item_id)


# ---- Download list ---------------------------------------------------------
def load_download_list(manifest_csv):
    """Tiles marked for download, in a stable order so chunk N always means the same tiles."""
    import pandas as pd
    df = pd.read_csv(manifest_csv, dtype={"system_index": str, "tile_id": str, "item_id": str})
    df = df[df["download"].astype(str).str.lower() == "true"]
    return df.sort_values("system_index").reset_index(drop=True)


# ---- Ledger ----------------------------------------------------------------
LEDGER_FIELDS = [
    "time", "tile_id", "system_index", "status", "attempts",
    "bytes", "bands", "width", "height", "nodata_frac_max",
    "native_bytes", "download_s", "resample_s", "message",
]


def append_ledger(ledger_csv, row):
    new = not os.path.exists(ledger_csv)
    with open(ledger_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})
        f.flush()
        os.fsync(f.fileno())


# ---- Validation (same checks as the EE pipeline) -------------------------------
NODATA_FRAC_THRESHOLD = 0.03   # a band with >3% NoData while another band is valid -> bad
UNIFORM_TOLERANCE = 0.02       # band NoData fractions within 2% of each other -> consistent
EMPTY_THRESHOLD = 0.99         # >=99% NoData in every band -> empty tile
NIR_ZERO_MAX = 0.75            # extra NIR-only zeros accepted (real zero NIR: water, incl. ocean on coastal tiles), share of pixels


def validate_tif(path, expected_scale=None):
    """Open a GeoTIFF and check it is usable. Returns (ok, info); info always has 'message'."""
    import rasterio
    info = {"bytes": "", "bands": "", "width": "", "height": "", "nodata_frac_max": "", "message": ""}
    try:
        info["bytes"] = os.path.getsize(path)
        with rasterio.open(path) as src:
            info["bands"], info["width"], info["height"] = src.count, src.width, src.height
            if src.count not in (3, 4):
                info["message"] = f"unexpected band count {src.count}"
                return False, info
            if src.dtypes[0] != "uint8":
                info["message"] = f"unexpected dtype {src.dtypes[0]}"
                return False, info
            if expected_scale is not None:
                res = abs(src.transform.a)
                if abs(res - expected_scale) > 0.01 * expected_scale:
                    info["message"] = f"pixel size {res:.3f} m, expected {expected_scale} m"
                    return False, info
            fracs = []
            for b in range(1, src.count + 1):
                m = src.read_masks(b)
                fracs.append(1.0 - np.count_nonzero(m) / m.size)
    except Exception as e:  # unreadable / truncated
        info["message"] = f"unreadable: {type(e).__name__}: {e}"
        return False, info

    info["nodata_frac_max"] = round(max(fracs), 5)
    if min(fracs) >= EMPTY_THRESHOLD:
        info["message"] = "empty: all bands NoData"
        return False, info
    if (max(fracs) - min(fracs)) >= UNIFORM_TOLERANCE and \
            any(f > NODATA_FRAC_THRESHOLD for f in fracs) and \
            any(f <= NODATA_FRAC_THRESHOLD for f in fracs):
        msg = ",".join(f"{f:.3f}" for f in fracs)
        # Some older tiles (OR 2012, 1 m) have real zero NIR values (water / deep shadow) where
        # R, G, B are valid; with NoData = 0 these read as NIR-only NoData. Accept when R, G, B
        # agree and only NIR has extra zeros (up to NIR_ZERO_MAX; OR 2014 coastal tiles reach 0.56 from ocean); anything else is still bad.
        rgb = fracs[:3]
        if len(fracs) == 4 and max(rgb) - min(rgb) < UNIFORM_TOLERANCE and \
                fracs[3] > max(rgb) and fracs[3] - max(rgb) <= NIR_ZERO_MAX:
            info["message"] = "ok (NIR-only zeros: " + msg + ")"
            return True, info
        info["message"] = "inconsistent NoData across bands: " + msg
        return False, info
    info["message"] = "ok"
    return True, info
