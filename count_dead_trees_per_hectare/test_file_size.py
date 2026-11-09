import os
import rasterio
import geopandas as gpd

with rasterio.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "co_forest_mask_100m.tif")) as src:
    print("CRS:", src.crs)
    print("Width, Height:", src.width, src.height)
    print("Pixel size:", src.transform.a, src.transform.e)
    print("Bounds:", src.bounds)




#gdf = gpd.read_file("/scratch/rxv7nr/heatmap_0.6m/NAIP_CO_2021_450_co_polygon2_vect/conf_m_3910703_se_13_060_20210906.gpkg")  # open one file

#print(len(gdf))
#gdf = gdf[gdf["conf"] >= 0.5]

#print(len(gdf))


# load Colorado boundary in any known geographic CRS (e.g., EPSG:4269 or EPSG:4326)
co = gpd.read_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Colorado_State_Boundary.shp"))

# reproject to EPSG:5070 (NAD83 / Conus Albers)
co_5070 = co.to_crs("EPSG:5070")

# get bounds
minx, miny, maxx, maxy = co_5070.total_bounds
print("Colorado in EPSG:5070 bounds:", minx, miny, maxx, maxy)