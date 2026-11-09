#import libraries
import os
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.enums import MergeAlg
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
import argparse

# 2.11.2026 Changelog
# Fixed double-counting of dead trees due to overlapping of NAIP tiles.
# Filtered to only include dead trees with a confidence of >=0.5 (50%)
# Fixed extent issue by reprojecting everything to 5070 Albers (B/C before it was cutting it off.

#To-DO: FIX WEIRD RASTER EXTENT ISSUE.
# reproject CRS to 5070 Albers for geopackage
# reproject colorado polygon to same and then define extent.


# === [1] Parse CLI Arguments ===
parser = argparse.ArgumentParser(description="Counts Points per Hectare")
parser.add_argument("--out_dir", default="/scratch/rxv7nr/trees_by_hectare/", help="Output base directory") #changed directory to mine
parser.add_argument("--roi", type=str, required=True, help="Partition for parallelizing files") 
args = parser.parse_args()

out_dir = args.out_dir
roi = args.roi

# import data
input_dir = "/scratch/rxv7nr/heatmap_0.6m/"
search_roi = f"{roi}_vect"

# Find the relavant folder for the specified region of interest (roi)
for f in os.listdir(input_dir):
    full_path = os.path.join(input_dir, f)
    if os.path.isdir(full_path) and search_roi in f:
        matching_folder = full_path
        print(f"Found folder named:{matching_folder}.", flush=True)
        break 
        
gpkg_files = [
    os.path.join(matching_folder, f)
    for f in os.listdir(matching_folder)
    if f.lower().endswith(".gpkg") and os.path.isfile(os.path.join(matching_folder, f))
]
print(f"✅Found {len(gpkg_files)} geopackages.", flush=True)

#Define the extent of the raster file using the mask.
with rasterio.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "co_forest_mask_100m.tif")) as src:
    mask_naip = src.read(1).astype(bool) #also, import raster
    #bounds = src.bounds  # returns left, bottom, right, top
    #minx, miny, maxx, maxy = bounds.left, bounds.bottom, bounds.right, bounds.top
    #transform_f = src.transform
    #width_f = src.width
    #height_f = src.height

#hardcoded from Colorado state boundary shape file projected to 5070 albers conus
minx = -1146491.5
maxx = -504612.5
miny = 1566911.2
maxy = 2073714.6

print(f"Global boundaries defined. MinX: {minx}. MaxX: {maxx}. MinY: {miny} MaxY: {maxy}", flush=True)
    
#define resolution and raster size
pixel_size = 100 #meters
width_f = int(np.ceil((maxx - minx) / pixel_size)) #np.ceil rounds to nearest integer because cannot have non whole pixel.
height_f = int(np.ceil((maxy - miny) / pixel_size))

#Define the transformation; I don't really understand this part
transform_f = from_origin(
    minx,
    maxy,
    pixel_size,
    pixel_size
)

#Intialize the big empty raster.
tree_count = np.zeros((height_f, width_f), dtype="int32")

# This works assuming no overlap, which we have checked for.
for i, gpkg in enumerate(gpkg_files, 1):
    print(f"[{i}/{len(gpkg_files)}] Processing {os.path.basename(gpkg)}", flush=True)

    gdf = gpd.read_file(gpkg) #open the geopackage
    gdf = gdf.to_crs("EPSG:5070")
    gdf = gdf[gdf["conf"] >= 0.5] #filter to only include trees that are 50% or more confident.
    
    if gdf.empty:
        continue

    partial = rasterize(
        ((p, 1) for p in gdf.geometry),
        out_shape=tree_count.shape,
        transform=transform_f,
        fill=0,
        dtype="int32",
        merge_alg=MergeAlg.add if hasattr(MergeAlg, "add") else MergeAlg.replace,
    )

    #tree_count += partial
    #here, only add values to those that are not filled (prevent overlap from overlapping NAIP tiles. This prioritizes the FIRST VALUE passed through it.
    mask = (tree_count == 0) & (partial > 0)
    tree_count[mask] = partial[mask] # in future, identify if they are the same trees (ASK HENRY for pipeline)

output_tif = f"/scratch/rxv7nr/trees_by_hectare/co_mort_grid2021_{roi}.tif"

with rasterio.open(
    output_tif,
    "w",
    driver="GTiff",
    height=tree_count.shape[0],
    width=tree_count.shape[1],
    count=1,                      # single-band raster
    dtype=tree_count.dtype,
    crs="EPSG:5070",
    transform=transform_f,
    nodata=0,                      # optional, see note below
    compress="lzw"
) as dst:
    dst.write(tree_count, 1)
    
print(f"✅Rasterized file saved for {roi} as {output_tif}.", flush=True)

