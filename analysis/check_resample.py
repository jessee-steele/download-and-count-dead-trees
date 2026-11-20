"""One-tile check: download the PC native tile, resample with ee_bilinear, compare with the EE tile."""
import importlib.util, os, sys, time
import numpy as np, rasterio, pandas as pd
PIPE = os.path.expanduser("~/download-and-count-dead-trees/download_naip_from_pc/pipeline")
sys.path.insert(0, PIPE)
spec = importlib.util.spec_from_file_location("dl", os.path.join(PIPE, "02_download_tiles.py"))
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
import pc_common as pc
SID = "m_3610301_ne_13_060_20210708"
OUT = "/scratch/rxv7nr/naip_pc/CO_2021/_check_resample"
os.makedirs(OUT, exist_ok=True)
EE = f"/scratch/rxv7nr/naip/CO_2021/tiles/{SID}.tif"
OLD = f"/scratch/rxv7nr/naip_pc/CO_2021/tiles/{SID}.tif"
m = pd.read_csv("/scratch/rxv7nr/naip_pc/CO_2021/manifest.csv", dtype=str)
href = m.loc[m.system_index == SID, "href"].iloc[0]
native = os.path.join(OUT, f"{SID}.native.tif")
t = time.time(); n, rs = dl.download(href, native); print(f"download {n/1e6:.0f} MB in {time.time()-t:.1f}s")
new = os.path.join(OUT, f"{SID}.tif")
t = time.time(); dl.resample(native, new, 1.0, "ee_bilinear", 4); print(f"ee_bilinear resample {time.time()-t:.1f}s")
print("validate:", pc.validate_tif(new, expected_scale=1.0))
with rasterio.open(native) as s: print("native", s.res, s.bounds)
os.remove(native)

def sharp(a):
    # mean |4-neighbour Laplacian| over interior valid pixels (same as scipy.ndimage.laplace there)
    a = a.astype(np.float32)
    lap = np.abs(a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1])
    return float(lap[a[1:-1, 1:-1] > 0].mean())

def common(p, q):
    with rasterio.open(p) as a, rasterio.open(q) as b:
        L, R = max(a.bounds.left, b.bounds.left), min(a.bounds.right, b.bounds.right)
        B_, T = max(a.bounds.bottom, b.bounds.bottom), min(a.bounds.top, b.bounds.top)
        wa = rasterio.windows.from_bounds(L, B_, R, T, a.transform).round_offsets().round_lengths()
        wb = rasterio.windows.from_bounds(L, B_, R, T, b.transform).round_offsets().round_lengths()
        return a.read(window=wa).astype(np.int16), b.read(window=wb).astype(np.int16)

for name, path in (("old GDAL bilinear", OLD), ("new ee_bilinear", new)):
    A, Bm = common(path, EE)
    v = (A > 0).all(0) & (Bm > 0).all(0)
    d = [np.abs(A[b][v] - Bm[b][v]).mean() for b in range(4)]
    exact = np.mean((A[:, v] == Bm[:, v]))
    print(f"{name:18s} vs EE: mean|diff| RGBN {np.round(d, 2)}, identical values {exact:.1%}, "
          f"R sharpness {sharp(A[0]):.2f} (EE {sharp(Bm[0]):.2f})")
