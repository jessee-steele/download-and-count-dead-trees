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

#first let's try to see how efficient it will be if we DO NOT BATCH BY POLYGON. AND JUST DO ALL AT ONCE.

# import data
input_dir = "/scratch/rxv7nr/heatmap_0.6m"
gpkg_files = []

with rasterio.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "co_forest_mask_100m.tif")) as src:
    mask_naip = src.read(1).astype(bool)

# Find all of the geopackage files in the directory
for root, _, files in os.walk(input_dir):
    for f in files:
        if f.lower().endswith(".gpkg"):
            gpkg_files.append(os.path.join(root, f))

print(f"Found {len(gpkg_files)} geopackages")

# Define global extent from files. I worry this will take a long time, so instead, I will hardcode these values for state of colorado.
global_minx = 1400000  # meters
global_maxx = 2050000  # meters
global_miny = 4250000  # meters
global_maxy = 4875000  # meters
#Compute the global extent.
#global_minx = np.inf
#global_miny = np.inf
#global_maxx = -np.inf
#global_maxy = -np.inf
#for gpkg in gpkg_files:
#    gdf = gpd.read_file(gpkg, rows=1)  # only read 1 row for speed
#    minx, miny, maxx, maxy = gdf.total_bounds

#    global_minx = min(global_minx, minx)
#    global_miny = min(global_miny, miny)
#    global_maxx = max(global_maxx, maxx)
#    global_maxy = max(global_maxy, maxy)

#print(f"Global boundaries defined. MinX: {global_minx}. MaxX: {global_maxx}. MinY: {global_miny} MaxY: {global_maxy}")
    
#Define resolution and raster size
pixel_size = 100 #meters
width_f = int(np.ceil((global_maxx - global_minx) / pixel_size)) #np.ceil() to round to integer
height_f = int(np.ceil((global_maxy - global_miny) / pixel_size))

#Define the transformation
transform_f = from_origin(
    global_minx,
    global_maxy,
    pixel_size,
    pixel_size
)

#Intialize the big empty raster.
tree_count = np.zeros((height_f, width_f), dtype="int32")

# For every point in the geodataframe,add its count to a raster.
tree_count = rasterize(
    [(p, 1) for p in gdf.geometry],
    out_shape=(height_f, width_f),
    transform=transform_f,
    fill=0,
    dtype="int32",
    merge_alg=MergeAlg.add if hasattr(MergeAlg, "add") else MergeAlg.replace,
)

# This works assuming no overlap, which we have checked for.
for i, gpkg in enumerate(gpkg_files, 1):
    print(f"[{i}/{len(gpkg_files)}] Processing {os.path.basename(gpkg)}")

    gdf = gpd.read_file(gpkg)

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

    tree_count += partial

    #add an occassional check to see how well it is exporting.
    if i in (5, 10, 25, 50):
        output_tif = f"/scratch/rxv7nr/trees_by_hectare/test_partial_{i}.tif"
    
        with rasterio.open(
            output_tif,
            "w",
            driver="GTiff",
            height=tree_count.shape[0],
            width=tree_count.shape[1],
            count=1,                      # single-band raster
            dtype=tree_count.dtype,
            crs="EPSG:26913",
            transform=transform_f,
            nodata=0,                      # optional, see note below
            compress="lzw"
        ) as dst:
            dst.write(tree_count, 1)
    else:
        continue

# Output a version that's not masked by forest
output_tif = "/scratch/rxv7nr/trees_by_hectare/co_mort_grid2021.tif"

with rasterio.open(
    output_tif,
    "w",
    driver="GTiff",
    height=tree_count.shape[0],
    width=tree_count.shape[1],
    count=1,                      # single-band raster
    dtype=tree_count.dtype,
    crs="EPSG:26913",
    transform=transform_f,
    nodata=0,                      # optional, see note below
    compress="lzw"
) as dst:
    dst.write(tree_count, 1)

# And then output a version that IS masked.
co_mort_grid_masked = np.where(mask_naip, tree_count.astype("float32"), np.nan) 

output_tif_masked = "/scratch/rxv7nr/trees_by_hectare/co_mort_grid_masked2021.tif"

with rasterio.open(
    output_tif_masked,
    "w",
    driver="GTiff",
    height=co_mort_grid_masked.shape[0],
    width=co_mort_grid_masked.shape[1],
    count=1,                      # single-band raster
    dtype=co_mort_grid_masked.dtype,
    crs="EPSG:26913",
    transform=transform_f,
    nodata=0,                      # optional, see note below
    compress="lzw"
) as dst:
    dst.write(co_mort_grid_masked, 1)
