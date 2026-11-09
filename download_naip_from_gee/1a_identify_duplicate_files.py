"""
Identify duplicate downloaded NAIP files between folders (due to overlapping polygon masks)
"""

import os
from glob import glob
from tqdm import tqdm
from datetime import datetime

NAIP_DIR = "/scratch/rxv7nr/NAIP_0.6m"

# === Step 1. Collect valid NAIP basenames ===
#searches through all subfolders in the NAIP_DIR folder and stores an array of their paths.
print(f"🔍 Scanning {NAIP_DIR} for TIFFs...")
naip_files = glob(os.path.join(NAIP_DIR, "**", "*.tif"), recursive=True)
#from the list above, separates to just the filename itself.
valid_bases = {os.path.splitext(os.path.basename(f))[0] for f in naip_files}
print(f"✅ Found {len(valid_bases)} valid NAIP TIFFs.")


# === Step 2. Identify duplicate files ===
unique = set()
duplicates = set()

for f in valid_bases:
    if f not in unique:
        unique.add(f)
    else:
        duplicates.add(f)

print(f"✅ After cleaning, there are {len(unique)} unique TIFFs.")
print(f"🧹 Found {len(duplicates)} duplicate TIFFs:")
print(duplicates)