#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hybrid GPU-safe multi-model tiled inference with geo-embedding support
and adaptive memory control.
"""

# =====================================================================
# ---------------- ENVIRONMENT FLAGS (must be before TF import) --------
# =====================================================================

import os
os.environ["XLA_FLAGS"] = "--xla_gpu_strict_conv_algorithm_picker=false --xla_gpu_autotune_level=1"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

# =====================================================================
# ---------------- IMPORTS --------------------------------------------
# =====================================================================

import time
import numpy as np
import rasterio
from rasterio.transform import xy as transform_xy
from rasterio.warp import transform as warp_transform
from rasterio.features import shapes
from shapely.geometry import shape
import geopandas as gpd
import tensorflow as tf
import GPUtil

from utils.segmentation import find_peaks, segment_crowns_from_confidence_map
from utils.geo import encode_geo

# ---- config import ----
import argparse, importlib
preparser = argparse.ArgumentParser(add_help=False)
preparser.add_argument('--config', type=str, default='config')
pre_args, _ = preparser.parse_known_args()
config = importlib.import_module(pre_args.config)

geo_mode  = getattr(config, 'geo_mode', 'none')
geo_freqs = getattr(config, 'geo_fourier_freqs', (1, 2, 4, 8))

# =====================================================================
# ---------------- GPU CONFIG -----------------------------------------
# =====================================================================

for gpu in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception as e:
        print(f"[WARN] Could not enable memory growth: {e}")

if getattr(config, 'use_mixed_precision', True):
    tf.keras.mixed_precision.set_global_policy('mixed_float16')

if getattr(config, 'use_xla', True):
    tf.config.optimizer.set_jit(True)

# =====================================================================
# ---------------- TILE HELPERS ---------------------------------------
# =====================================================================

def _tile_starts(length: int, tile_size: int, stride: int):
    xs = list(range(0, max(length - tile_size, 0) + 1, stride))
    if xs and xs[-1] + tile_size < length:
        xs.append(length - tile_size)
    if not xs:
        xs = [0]
    return xs

def _infer_nbands_and_expect_geo(model):
    if isinstance(model.input_shape, (list, tuple)) and len(model.input_shape) == 2:
        return model.input_shape[0][-1], True
    return model.input_shape[-1], False

# =====================================================================
# ---------------- PREDICT FUNCTION WRAPPER ----------------------------
# =====================================================================

def make_predict_fn(model):
    """Create a compiled tf.function predict function for stability."""
    @tf.function(reduce_retracing=True)
    def predict(imgs, geos=None):
        if geos is not None:
            return model([imgs, geos], training=False)
        return model(imgs, training=False)
    return predict

# =====================================================================
# ---------------- MAIN HYBRID INFERENCE -------------------------------
# =====================================================================
def _tiled_peak_finding(
    conf_map,
    input_size,
    overlap,
    min_distance,
    threshold_abs,
    threshold_rel,
    method="combine"
):
    """
    Perform tiled peak finding directly on an in-memory confidence map array.

    Args:
        conf_map (np.ndarray): 2D confidence array (float32)
        input_size (int): Core tile size (without overlap)
        overlap (int): Number of pixels to overlap between tiles
        min_distance (int): Minimum pixel distance between peaks
        threshold_abs (float): Absolute confidence threshold
        threshold_rel (float): Relative threshold (e.g., 0.3)
        method (str): 'combine', 'local_max', etc.

    Returns:
        indices_concat (np.ndarray): Nx2 array of (row, col)
        values_concat (np.ndarray): N array of confidence values
    """
    height, width = conf_map.shape 
    padded_size = input_size + 2 * overlap

    all_indices = []
    all_peak_values = []

    for row in range(0, height, input_size):
        for col in range(0, width, input_size):
            r0 = max(0, row - overlap)
            r1 = min(height, row + input_size + overlap)
            c0 = max(0, col - overlap)
            c1 = min(width, col + input_size + overlap)

            image = conf_map[r0:r1, c0:c1]

            # Detect peaks in this tile
            intersection, peak_vals = find_peaks(
                image,
                method=method,
                min_distance=min_distance,
                threshold_abs=threshold_abs,
                threshold_rel=threshold_rel
            )

            if intersection.size == 0:
                continue

            # Keep only peaks inside valid core area (exclude overlaps)
            mask_valid = (
                (intersection[:, 0] >= (0 if r0 == 0 else overlap)) &
                (intersection[:, 0] < (r1 - r0 - (0 if r1 == height else overlap))) &
                (intersection[:, 1] >= (0 if c0 == 0 else overlap)) &
                (intersection[:, 1] < (c1 - c0 - (0 if c1 == width else overlap)))
            )

            intersection = intersection[mask_valid]
            peak_vals = peak_vals[mask_valid]

            # Convert to global coordinates
            intersection[:, 0] += r0
            intersection[:, 1] += c0

            if intersection.size > 0:
                all_indices.append(intersection)
                all_peak_values.append(peak_vals)

    if len(all_indices) == 0:
        return np.empty((0, 2), dtype=int), np.array([])

    indices_concat = np.concatenate(all_indices, axis=0)
    values_concat = np.concatenate(all_peak_values, axis=0)
    return indices_concat, values_concat


def run_tiled_inference(
    models,
    input_path,
    output_path,
    min_distance,
    threshold_abs,
    threshold_rel,
    tile_size=2048,
    overlap=32,
):
    """Run memory-safe inference across tiled imagery using one tile per GPU batch."""

    if not isinstance(models, (list, tuple)):
        models = [models]

    predict_fns = [make_predict_fn(m) for m in models]
    stride = tile_size
    padded_size = tile_size + 2 * overlap
    nbands, expects_geo = _infer_nbands_and_expect_geo(models[0])

    print(f"[INFO] Running hybrid inference with {len(models)} model(s), "
          f"{'geo-aware' if expects_geo else 'image-only'} mode")

    with rasterio.open(input_path, "r") as src:
        meta = src.meta.copy()
        height, width = meta["height"], meta["width"]
        transform, crs = src.transform, src.crs

        mean_conf = np.zeros((height, width), dtype=np.float32)
        counts = np.zeros_like(mean_conf, dtype=np.uint8)

        h_steps = _tile_starts(height, tile_size, stride)
        w_steps = _tile_starts(width, tile_size, stride)
        t0 = time.perf_counter()

        try:
            for r in h_steps:
                for c in w_steps:
                    r0, r1 = max(0, r - overlap), min(height, r + tile_size + overlap)
                    c0, c1 = max(0, c - overlap), min(width, c + tile_size + overlap)

                    tile = src.read(
                        range(1, nbands + 1),
                        window=rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
                    ).transpose(1, 2, 0)[None, ...].astype(np.float32)

                    pad_h, pad_w = padded_size - tile.shape[1], padded_size - tile.shape[2]
                    if pad_h > 0 or pad_w > 0:
                        tile = np.pad(tile, ((0,0),(0,pad_h),(0,pad_w),(0,0)), mode="constant")

                    # ---------------- GEO EMBEDDING ----------------
                    geo_vec = None
                    if expects_geo and geo_mode not in (None, "none"):
                        core_h = min(tile_size, height - r)
                        core_w = min(tile_size, width - c)
                        row_c, col_c = r + core_h // 2, c + core_w // 2
                        x_c, y_c = transform_xy(transform, row_c, col_c)
                        if crs and crs.to_string() != "EPSG:4326":
                            lon_arr, lat_arr = warp_transform(crs.to_string(), "EPSG:4326", [x_c], [y_c])
                            lon, lat = float(lon_arr[0]), float(lat_arr[0])
                        else:
                            lon, lat = float(x_c), float(y_c)
                        if geo_mode == "unit":
                            geo_vec = encode_geo(lat, lon, mode="unit").astype("float32")
                        else:
                            geo_vec = encode_geo(lat, lon, mode="fourier", freqs=geo_freqs).astype("float32")
                        geo_vec = geo_vec[None, ...]

                    # ---------------- MODEL PREDICTION ----------------
                    preds_sum = 0
                    for fn in predict_fns:
                        preds_sum += fn([tile, geo_vec]) if expects_geo else fn(tile)
                    preds = preds_sum / len(predict_fns)

                    top = overlap if r > 0 else 0
                    bottom = overlap if r + tile_size < height else 0
                    left = overlap if c > 0 else 0
                    right = overlap if c + tile_size < width else 0
                    
                    preds = preds.numpy()[0, top:preds.shape[1]-bottom, left:preds.shape[2]-right, 0]

                    h = min(height - r, preds.shape[0])
                    w = min(width - c, preds.shape[1])
                    mean_conf[r:r+h, c:c+w] += preds[:h, :w]
                    counts[r:r+h, c:c+w] += 1

                    del tile, geo_vec, preds, preds_sum

        except KeyboardInterrupt:
            print("\n[INFO] Inference interrupted by user. Cleaning up GPU memory...")
            tf.keras.backend.clear_session()
            return

        np.divide(mean_conf, np.maximum(counts, 1), out=mean_conf)
        print(f"[TIMING] Inference complete in {(time.perf_counter() - t0):.2f}s")

    # SAVE RASTER (scaled ×10000, int16)
    scaled_conf = mean_conf * 10000
    np.maximum(scaled_conf, 0, out=scaled_conf)
    scaled_conf = scaled_conf.astype("int16", copy=False)
    meta.update(dtype="int16", count=1, compress="lzw")
    
    # output_path already points to <...>_raster/conf_<tile>.tif
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(scaled_conf, 1)
    
    print(f"✅ Saved confidence raster (scaled ×10000, int16) → {output_path}")

    # =================================================================
    # POSTPROCESS USING FLOAT MAP (keep GPKG in same --output folder)
    # =================================================================
    
    _postprocess_confidence(
        conf_map=mean_conf,
        transform=transform,
        crs=crs,
        output_path=output_path,   # keep passing raster path
        min_distance=min_distance,
        threshold_abs=threshold_abs,
        threshold_rel=threshold_rel
    )

    tf.keras.backend.clear_session()


# =====================================================================
# ---------------- POSTPROCESS ----------------------------------------
# =====================================================================

def _postprocess_confidence(conf_map, transform, crs, output_path,
                            min_distance, threshold_abs, threshold_rel):
    if not getattr(config, 'output_centroids', True):
        return

    method = getattr(config, 'peak_method', 'combine')
    t0 = time.perf_counter()

    # Instead of find_peaks(conf_map, ...), use tiled reading from the saved raster
    indices, peak_values = _tiled_peak_finding(
        conf_map=conf_map,             # << use the saved confidence raster file
        input_size=256,
        overlap=32,
        min_distance=min_distance,
        threshold_abs=threshold_abs,
        threshold_rel=threshold_rel,
        method=method
    )
    print(f"Peaks: {len(indices)} found in {time.perf_counter()-t0:.1f}s")

    if indices.size == 0:
        gdf = gpd.GeoDataFrame(columns=["conf", "geometry"], geometry="geometry", crs=crs)
    else:
        x, y = rasterio.transform.xy(transform, indices[:, 0], indices[:, 1])
        gdf = gpd.GeoDataFrame({'conf': peak_values},
                               geometry=gpd.points_from_xy(x, y), crs=crs)

    # Save vector output to a sibling "_vect" directory
    raster_dir = os.path.dirname(output_path)
    vect_dir = raster_dir.replace("_raster", "_vect")
    os.makedirs(vect_dir, exist_ok=True)
    
    base_name = os.path.basename(os.path.splitext(output_path)[0]) + ".gpkg"
    vector_output_path = os.path.join(vect_dir, base_name)

    gdf.to_file(vector_output_path, driver="GPKG", mode="w")
    print(f"Saved {len(gdf)} centroids → {vector_output_path}")


    # if getattr(config, 'output_crowns', False):
    #     labels, peak_values = segment_crowns_from_confidence_map(
    #         conf_map, indices, peak_values,
    #         dynamic_thresh_ratio=getattr(config, 'dynamic_thresh_ratio', 0.8))
    #     crown_geoms, crown_ids, crown_confidences = [], [], []
    #     for geom, val in shapes(labels.astype(np.int32),
    #                             mask=(labels > 0), transform=transform):
    #         if val > 0:
    #             crown_geoms.append(shape(geom))
    #             crown_ids.append(int(val))
    #             crown_confidences.append(
    #                 peak_values[int(val) - 1] if int(val) <= len(peak_values) else np.nan)

    #     crown_gdf = gpd.GeoDataFrame({'id': crown_ids,
    #                                   'confidence': crown_confidences},
    #                                  geometry=crown_geoms, crs=crs)
    #     crown_output_path = os.path.splitext(output_path)[0] + "_crowns.gpkg"
    #     crown_gdf.to_file(crown_output_path, driver="GPKG")
    #     print(f"Saved {len(crown_gdf)} crowns → {crown_output_path}")
