"""Test 2, step 1 (CPU): re-make AZ 1 m tiles from the 0.3 m source with shifted 1 m grids.

Usage: python phase_prep.py sid [sid ...]
For each tile: download the native image from Planetary Computer (same href and download
function as 02_download_tiles.py) to AZ_2023/test_resample_phase/_native/, then write
  <sid>__p0.tif      point-bilinear exactly as the pipeline (grid at the image's top-left corner)
                     -> must equal tiles/<sid>.tif (checked)
  <sid>__px03.tif    same, 1 m grid shifted 0.3 m east
  <sid>__pxy05.tif   shifted 0.5 m east and 0.5 m south
  <sid>__py07.tif    shifted 0.7 m south
  <sid>__area.tif    GDAL 'average' resampling (anti-aliased area mean), grid as p0
Nothing in the pipeline folders is changed.
"""
import importlib.machinery
import os
import sys

import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
sys.path.insert(0, PIPE)
dl = importlib.machinery.SourceFileLoader("dl02", f"{PIPE}/02_download_tiles.py").load_module()
import pc_common as pc  # noqa: E402

R = "/scratch/rxv7nr/naip_pc/AZ_2023"
OUT = f"{R}/test_resample_phase"
os.makedirs(f"{OUT}/_native", exist_ok=True)
SHIFTS = {"p0": (0, 0), "px03": (0.3, 0), "pxy05": (0.5, 0.5), "py07": (0, 0.7)}


def point_bilinear(native, out, scale=1.0, dx=0.0, dy=0.0, block_rows=512):
    """02_download_tiles.resample_point_bilinear with the output grid shifted by dx (east) and
    dy (south) metres. dx = dy = 0 is identical to the pipeline."""
    with rasterio.open(native) as src:
        left, bottom, right, top = src.bounds
        rx, ry = src.res
        width = int(round((right - left) / scale))
        height = int(round((top - bottom) / scale))
        nb = src.count
        fx = ((np.arange(width) + 0.5) * scale + dx) / rx - 0.5
        x0 = np.clip(np.floor(fx).astype(np.int64), 0, src.width - 1)
        x1 = np.clip(x0 + 1, 0, src.width - 1)
        wx = np.clip(fx - x0, 0, 1).astype(np.float32)
        fy_all = ((np.arange(height) + 0.5) * scale + dy) / ry - 0.5
        prof = dict(dl.PROFILE, width=width, height=height, count=nb, dtype="uint8", nodata=0,
                    crs=src.crs, transform=from_origin(left + dx, top - dy, scale, scale))
        if nb == 4:
            prof.update(photometric="RGB", alpha="UNSPECIFIED")
        with rasterio.open(out, "w", **prof) as dst:
            for r0 in range(0, height, block_rows):
                fy = fy_all[r0:r0 + block_rows]
                y0 = np.clip(np.floor(fy).astype(np.int64), 0, src.height - 1)
                y1 = np.clip(y0 + 1, 0, src.height - 1)
                wy = np.clip(fy - y0, 0, 1).astype(np.float32)[:, None]
                ra, rb = int(y0.min()), int(y1.max())
                a = src.read(window=Window(0, ra, src.width, rb - ra + 1))
                y0l, y1l = y0 - ra, y1 - ra
                nod = (a == 0).all(0)
                bad = nod[y0l][:, x0] | nod[y0l][:, x1] | nod[y1l][:, x0] | nod[y1l][:, x1]
                o = np.empty((nb, len(fy), width), dtype=np.uint8)
                for b in range(nb):
                    top_r = a[b][y0l].astype(np.float32)
                    bot_r = a[b][y1l].astype(np.float32)
                    t = top_r[:, x0] * (1 - wx) + top_r[:, x1] * wx
                    u = bot_r[:, x0] * (1 - wx) + bot_r[:, x1] * wx
                    v = np.rint(t * (1 - wy) + u * wy)
                    v[bad] = 0
                    o[b] = np.clip(v, 0, 255).astype(np.uint8)
                dst.write(o, window=Window(0, r0, width, len(fy)))
            if nb == 4:
                dst.descriptions = ("R", "G", "B", "N")
                dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined]


todo = pc.load_download_list(f"{R}/manifest.csv").set_index("system_index")
for sid in sys.argv[1:]:
    native = f"{OUT}/_native/{sid}.tif"
    if not os.path.exists(native):
        nbytes, _ = dl.download(todo.loc[sid, "href"], native, connections=8)
        print(f"{sid}: downloaded {nbytes / 1e6:.0f} MB", flush=True)
    with rasterio.open(native) as s:
        print(f"  native {s.width}x{s.height}, res {s.res}, crs {s.crs}", flush=True)
    for name, (dx, dy) in SHIFTS.items():
        point_bilinear(native, f"{OUT}/{sid}__{name}.tif", dx=dx, dy=dy)
    dl.resample(native, f"{OUT}/{sid}__area.tif", 1.0, "average", 4)
    with rasterio.open(f"{OUT}/{sid}__p0.tif") as a, rasterio.open(f"{R}/tiles/{sid}.tif") as b:
        same = a.transform == b.transform and a.shape == b.shape and np.array_equal(a.read(), b.read())
    print(f"  p0 identical to the pipeline tile: {same}", flush=True)
    with rasterio.open(f"{OUT}/{sid}__p0.tif") as a:
        x0 = a.read(window=Window(1000, 1000, 2000, 2000)).astype(np.float32).mean(0)
    for name in ["px03", "pxy05", "py07", "area"]:
        with rasterio.open(f"{OUT}/{sid}__{name}.tif") as b:
            x1 = b.read(window=Window(1000, 1000, 2000, 2000)).astype(np.float32).mean(0)
        print(f"  {name}: pixel r vs p0 {np.corrcoef(x0.ravel(), x1.ravel())[0, 1]:.3f}, "
              f"mean |diff| {np.abs(x0 - x1).mean():.2f} DN, sharpness (mean |grad|) "
              f"{np.mean(np.abs(np.diff(x1, axis=1))):.2f} vs p0 {np.mean(np.abs(np.diff(x0, axis=1))):.2f}", flush=True)
