# utils/geo.py
import numpy as np
from pyproj import Transformer

def encode_geo(lat_deg: float, lon_deg: float, mode="unit", freqs=(1,2,4,8)):
    if mode is None or mode == "none":
        return None
    if mode == "unit":
        φ = np.deg2rad(lat_deg); λ = np.deg2rad(lon_deg)
        return np.array([np.cos(φ)*np.cos(λ),
                         np.cos(φ)*np.sin(λ),
                         np.sin(φ)], dtype="float32")           # shape (3,)
    if mode == "fourier":
        lat_n, lon_n = lat_deg/90.0, lon_deg/180.0
        feats = []
        for f in freqs:
            feats += [np.sin(2*np.pi*f*lat_n), np.cos(2*np.pi*f*lat_n),
                      np.sin(2*np.pi*f*lon_n), np.cos(2*np.pi*f*lon_n)]
        return np.asarray(feats, dtype="float32")               # shape (4*2*2=16,)
    raise ValueError(f"Unknown geo mode: {mode}")

def centroid_wgs84_from_src(src):
    # center of raster bounds -> WGS84
    minx, miny, maxx, maxy = src.bounds
    cx, cy = (minx+maxx)/2.0, (miny+maxy)/2.0
    tr = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(cx, cy)
    return lat, lon
