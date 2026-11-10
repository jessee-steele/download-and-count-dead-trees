# === segmentation.py ===
import numpy as np
import geopandas as gpd
from shapely.geometry import shape
from rasterio.features import shapes
from skimage.segmentation import watershed
from scipy.ndimage import distance_transform_edt
from skimage.morphology import opening, disk


import argparse
import importlib
preparser = argparse.ArgumentParser(add_help=False)
preparser.add_argument('--config', type=str, default='config', help='Python config module name without .py')
pre_args, _ = preparser.parse_known_args()
config = importlib.import_module(pre_args.config)

import numpy as np
from skimage.feature import peak_local_max
from skimage.morphology import h_maxima

from skimage.feature import peak_local_max
from skimage.morphology import h_maxima
from scipy import ndimage as ndi
import numpy as np


def add_positional_noise(image, scale=1e-8):
    """
    Adds a deterministic checkerboard-style bias (1/0 pattern) to break ties.
    
    Args:
        image (np.ndarray): 2D float array (confidence map)
        scale (float): magnitude of bias (1e-8 ~ 1e-7)
    """
    h, w = image.shape
    # Create checkerboard mask: 1, 0 alternating pattern
    mask = (np.indices((h, w)).sum(axis=0) % 2).astype(np.float32)
    return image + mask * scale

def find_peaks(
    image,
    method="peak",
    min_distance=1,
    threshold_abs=0.35,
    threshold_rel=None,
    h_value=0.2
):
    """
    Detect peaks while ensuring only one per plateau (flat region of equal values).
    Combines deterministic tie-breaking and local deduplication.

    Args:
        image (np.ndarray): 2D array.
        method (str): 'peak', 'h_maxima', or 'combine'.
        min_distance (int): Minimum distance between peaks.
        threshold_abs (float): Absolute intensity threshold.
        threshold_rel (float): Relative threshold (fraction of max intensity).
        h_value (float): Height threshold for h-maxima.
    Returns:
        coords (np.ndarray): Nx2 array of peak (row, col) coordinates.
        values (np.ndarray): Corresponding peak values.
    """
    
    # --- Core peak extraction
    if method == "peak":
        coords = peak_local_max(
            image, min_distance=min_distance,
            threshold_abs=threshold_abs, threshold_rel=threshold_rel,
            exclude_border=False
        )
    elif method == "h_maxima":
        coords = np.column_stack(np.nonzero(h_maxima(image, h=h_value)))
    elif method == "combine":
        mask_h = h_maxima(image, h=h_value)
        coords_h = np.column_stack(np.nonzero(mask_h))
        coords_p = peak_local_max(
            image, min_distance=min_distance,
            threshold_abs=threshold_abs, threshold_rel=threshold_rel,
            exclude_border=False
        )
        if coords_h.size and coords_p.size:
            view = np.dtype([('r', coords_h.dtype), ('c', coords_h.dtype)])
            inter = np.intersect1d(coords_h.view(view), coords_p.view(view))
            coords = inter.view(coords_h.dtype).reshape(-1, 2)
        else:
            return np.empty((0, 2), int), np.array([])
    else:
        raise ValueError(f"Unsupported method: {method}")

    if coords.size == 0:
        return np.empty((0, 2), int), np.array([])

    # --- Deduplicate connected equal-value peaks efficiently
    mask = np.zeros_like(image, dtype=bool)
    mask[tuple(coords.T)] = True
    labeled, n = ndi.label(mask)

    if n == 1:
        # single connected region (fast path)
        vals = image[coords[:, 0], coords[:, 1]]
        best_idx = np.argmax(vals)
        return coords[best_idx:best_idx+1], vals[best_idx:best_idx+1]

    centers = ndi.center_of_mass(image, labeled, range(1, n+1))
    centers = np.round(np.array(centers)).astype(int)
    centers[:, 0] = np.clip(centers[:, 0], 0, image.shape[0]-1)
    centers[:, 1] = np.clip(centers[:, 1], 0, image.shape[1]-1)
    values = image[centers[:, 0], centers[:, 1]]

    return centers, values


def segment_crowns_from_confidence_map(confidence_map, indices, values, dynamic_thresh_ratio):
    """
    Segment tree crowns using confidence map, peak indices, and their values.

    Parameters:
        confidence_map (np.ndarray): 2D confidence array.
        indices (np.ndarray): N x 2 array of peak (row, col) coordinates.
        values (np.ndarray): 1D array of confidence values at the peaks.
        dynamic_thresh_ratio (float): Fraction of peak value to use as dynamic threshold.

    Returns:
        labels (np.ndarray): Labeled crown regions.
        np.ndarray: Filtered peak values used for valid markers.
    """
    norm_map = confidence_map.astype(np.float32)

    markers = np.zeros_like(norm_map, dtype=np.int32)
    local_thresh_map = np.zeros_like(norm_map, dtype=np.float32)

    peak_values = []

    marker_id = 1
    for (r, c), peak_val in zip(indices, values):
        if not (0 <= r < norm_map.shape[0] and 0 <= c < norm_map.shape[1]):
            continue
        if peak_val < config.crown_min_value:
            continue

        markers[r, c] = marker_id
        local_thresh_map[r, c] = peak_val * dynamic_thresh_ratio
        peak_values.append(peak_val)
        marker_id += 1

    seed_mask = local_thresh_map > 0
    _, dt_indices = distance_transform_edt(~seed_mask, return_indices=True)
    propagated_thresh_map = local_thresh_map[dt_indices[0], dt_indices[1]]

    mask = norm_map >= propagated_thresh_map
    mask_cleaned = opening(mask, disk(1))

    labels = watershed(-norm_map, markers=markers, mask=mask_cleaned)

    return labels, np.array(peak_values)


