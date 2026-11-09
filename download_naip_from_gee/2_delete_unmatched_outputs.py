#!/usr/bin/env python3
"""
Delete output files whose base names do NOT exist in the NAIP input directory.
"""

import os
from glob import glob
from tqdm import tqdm
from datetime import datetime

# === Settings ===
NAIP_DIR = "/scratch/apm5rt/NAIP_1m"
# OUT_DIR = "/scratch/apm5rt/segmentation_1m"
OUT_DIR = "/scratch/apm5rt/heatmap_1m"
LOG_FILE = f"deleted_unmatched_outputs_{datetime.now():%Y%m%d_%H%M%S}.txt"

# === Step 1. Collect valid NAIP basenames ===
print(f"🔍 Scanning {NAIP_DIR} for valid TIFFs...")
naip_files = glob(os.path.join(NAIP_DIR, "**", "*.tif"), recursive=True)
valid_bases = {os.path.splitext(os.path.basename(f))[0] for f in naip_files}
print(f"✅ Found {len(valid_bases)} valid NAIP TIFFs.")

# === Step 2. Walk output directory ===
deleted_files = []

print(f"🧹 Checking {OUT_DIR} for unmatched output files...")
for root, _, files in os.walk(OUT_DIR):
    for file in files:
        stem = os.path.splitext(file)[0]
        # Delete if no matching base (substring match)
        if not any(base in stem for base in valid_bases):
            path = os.path.join(root, file)
            try:
                os.remove(path)
                deleted_files.append(path)
            except Exception as e:
                print(f"⚠️ Could not delete {path}: {e}")

# === Step 3. Save deleted list ===
if deleted_files:
    with open(LOG_FILE, "w") as f:
        for path in deleted_files:
            f.write(path + "\n")
    print(f"\n🗑️ Deleted {len(deleted_files)} unmatched files.")
    print(f"📝 Log saved to: {LOG_FILE}")
else:
    print("✅ No unmatched files found. Output directory is clean.")
