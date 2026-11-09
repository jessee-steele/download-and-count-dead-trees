#!/usr/bin/env python3
"""
Robust NAIP downloader with automatic resume and rate-limit handling.
Downloads only missing images, throttles safely, and retries on 429 errors.
"""

import ee
import geemap
import os
import argparse
import random
import time
from datetime import datetime

# === [1] Parse CLI Arguments ===
parser = argparse.ArgumentParser(description="Robust NAIP downloader (auto-resume + rate-limit handling)")
parser.add_argument("--state", required=True, help="State ID (e.g., CA, GA, VA)")
parser.add_argument("--year", type=int, required=True, help="Year (e.g., 2022)")
parser.add_argument("--scale", type=float, default=1, help="Export resolution in meters")
parser.add_argument("--out_dir", default="/scratch/rxv7nr/NAIP_0.6m", help="Output base directory") #changed directory to mine
parser.add_argument("--threads", type=int, default=3, help="Threads for geemap.download_ee_image_collection (<=3 recommended)") ## need to change this to max_requests or max_CPUs?
parser.add_argument("--roi", type=str, required=True, help="name of the region of interest on GEE for downloading images; try not to download more than 500 tiles in one pull.") 
#parser.add_argument("--max_requests", type=int, default=, help="Max concurrent EE download requests (1–2 recommended)") #theoretically up to 40. Try 3 next.
#parser.add_argument("--max_cpus", type=int, default=3, help="Max CPUs for EE tasks (keep low to avoid throttling)")
parser.add_argument("--max_retries", type=int, default=8, help="Max retry attempts per batch")
parser.add_argument("--key_path",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys", "naip-dead-trees-aa5ecf5f7939.json"),
                    help="Service-account key JSON (default: keys/ next to this script)")
args = parser.parse_args()

state_id = args.state
year = args.year
scale = args.scale
roi = args.roi

# === [2] Authenticate & initialize ===
service_account = 'hpc-access@naip-dead-trees.iam.gserviceaccount.com' #changed "ghost-forest-us" to my project ID, "naip-dead-trees"
key_path = args.key_path # service-account key created in Google Cloud; lives in download_naip_from_gee/keys/ (gitignored)
credentials = ee.ServiceAccountCredentials(service_account, key_path)
ee.Initialize(credentials, project='naip-dead-trees') #changed to my Project ID, found in Google Cloud

# === [3] Define region ===
state = ee.FeatureCollection('TIGER/2016/States').filter(ee.Filter.eq('STUSPS', state_id)) ####
#domain = ee.FeatureCollection('projects/naip-dead-trees/assets/co-forest-boundary') ## changed to a polygon of forest boundaries that I made in ArcGIS Pro and uploaded to Google Earth Engine.
#domain = ee.FeatureCollection('projects/naip-dead-trees/assets/test_polygon') ## This test worked successfully, doing around 500 images.
domain = ee.FeatureCollection(f'projects/naip-dead-trees/assets/{roi}')

naip = (
    ee.ImageCollection('USDA/NAIP/DOQQ')
    .filterBounds(state) 
    .filterBounds(domain) #Now should be clipping forest bounds.
    .filterDate(f'{year}-01-01', f'{year}-12-31')
)

count = int(naip.size().getInfo())
folder_name = f'NAIP_{state_id}_{year}_{count}_{roi}'
out_dir = os.path.join(args.out_dir, folder_name)
os.makedirs(out_dir, exist_ok=True)

print(f"📂 Export folder: {out_dir}", flush=True) #consider adding ", flush=True" to the end of the print statement after the quotation. ORRRR put the -u flag in the batch download file after python3: python3 -u

# === [4] Find existing tiles ===
existing = {os.path.splitext(f)[0] for f in os.listdir(out_dir) if f.endswith(".tif")}
all_indexes = naip.aggregate_array('system:index').getInfo()
to_download = [ix for ix in all_indexes if ix not in existing]

print(f"🔎 Found {len(existing)} existing tiles", flush=True)
print(f"✅ {len(to_download)} images to download ({count - len(to_download)} skipped)", flush=True)

if not to_download:
    print("🎉 All images already downloaded. Nothing to do.", flush=True)
    exit(0)

# === [5] Filter un-downloaded NAIP tiles ===
filtered = naip.filter(ee.Filter.inList('system:index', to_download))

# === [6] Define retrying download ===
def safe_download(img_coll, out_dir, attempt=1):
    """Try downloading with backoff on 429 or transient errors."""
    try:
        geemap.download_ee_image_collection(
            img_coll,
            out_dir,
            scale=scale,
            resampling="bilinear",
            num_threads=args.threads,
            #max_requests=args.max_requests,
            #max_cpus=args.max_cpus,  #num_threads=args.threads, ## MODIFY TO CHANGETO NUMBER OF REQUESTS
            overwrite=True
        )
        print("✅ Download completed successfully.", flush=True)
        return True
    except Exception as e:
        msg = str(e)
        if "Too Many Requests" in msg or "429" in msg or "Rate" in msg:
            wait = int(30 * (1.8 ** attempt) + random.uniform(0, 30))
            print(f"⚠️  Rate-limited (attempt {attempt}/{args.max_retries}), waiting {wait}s...", flush=True)
            time.sleep(wait)
            return safe_download(img_coll, out_dir, attempt + 1) if attempt < args.max_retries else False
        elif "timed out" in msg or "Connection reset" in msg:
            wait = int(15 * attempt + random.uniform(0, 10))
            print(f"🌐 Network issue (attempt {attempt}), retrying in {wait}s...", flush=True)
            time.sleep(wait)
            return safe_download(img_coll, out_dir, attempt + 1) if attempt < args.max_retries else False
        else:
            print(f"❌ Non-retryable error: {e}", flush=True)
            return False

# === [7] Chunking to avoid overload ===
# Large states can exceed limits; split into batches of 100–200 images
BATCH_SIZE = 10 #changed down to 10 from 100 from 150
batches = [to_download[i:i+BATCH_SIZE] for i in range(0, len(to_download), BATCH_SIZE)]
print(f"🧩 Split into {len(batches)} batches of up to {BATCH_SIZE} images.", flush=True)

# === [7.5] Persistent failed log file (append across all runs) ===
failed_log = os.path.join(out_dir, "failed_downloads.txt")

def log_failed(batch_ids):
    """Append failed image output paths to a persistent log file."""
    if not batch_ids:
        return
    with open(failed_log, "a") as f:
        for ix in batch_ids:
            f.write(os.path.join(out_dir, f"{ix}.tif") + "\n")
    print(f"📝 Logged {len(batch_ids)} failed tiles to {failed_log}", flush=True)


completed = 0
for i, batch in enumerate(batches, 1):
    print(f"\n🛰️ Batch {i}/{len(batches)} — {len(batch)} images", flush=True)

    ee.Initialize(credentials, project='naip-dead-trees')  # 🔄 reset session #changed Project ID to "naip-dead-trees"

    subset = naip.filter(ee.Filter.inList('system:index', batch))
    success = safe_download(subset, out_dir)
    if success:
        completed += len(batch)
        print(f"✅ Batch {i} done ({completed}/{len(to_download)} total)", flush=True)
    else:
        print(f"❌ Batch {i} failed after retries.", flush=True)
        log_failed(batch)

print("\n🎯 Download job finished.", flush=True)
print(f"Downloaded or verified {completed} of {len(to_download)} images.", flush=True)
