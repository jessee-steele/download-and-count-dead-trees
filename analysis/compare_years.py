"""Same quarter-quads in two years: image statistics (per-band mean/sd, sharpness, NDVI) and
detection counts, to see why one year detects far fewer trees.
Usage: python compare_years.py SY_A SY_B n_tiles"""
import csv, glob, os, sys
import numpy as np, rasterio
from rasterio.windows import Window
R = "/scratch/rxv7nr/naip_pc"
A, B, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
def idx(sy):
    return {os.path.basename(p)[:12]: p for p in glob.glob(f"{R}/{sy}/tiles/*.tif")}
def counts(sy):
    return {r["system_index"][:12]: int(r["n_points"]) for r in csv.DictReader(open(f"{R}/{sy}/hectares/hectares_{sy}_tiles.csv"))}
ia, ib = idx(A), idx(B)
ca, cb = counts(A), counts(B)
common = sorted(k for k in set(ia) & set(ib) if cb.get(k, 0) >= 2000)
rng = np.random.default_rng(0)
pick = rng.choice(common, size=min(n, len(common)), replace=False)
def stats(p):
    with rasterio.open(p) as s:
        h, w = s.height, s.width
        x = s.read(window=Window(w // 2 - 1000, h // 2 - 1000, 2000, 2000)).astype(np.float32)
        meta = (s.count, s.res[0], s.dtypes[0])
    v = np.all(x > 0, 0)
    br = x[:3].mean(0)
    sharp = np.mean(np.abs(np.diff(br, axis=1))[v[:, 1:]])
    ndvi = ((x[3] - x[0]) / np.maximum(x[3] + x[0], 1))[v].mean() if x.shape[0] == 4 else np.nan
    return meta, [x[i][v].mean() for i in range(x.shape[0])], [x[i][v].std() for i in range(x.shape[0])], sharp, ndvi
print(f"{len(common)} QQs in both with >= 2000 points in {B}; showing {len(pick)} (2 km centre window)")
for k in pick:
    ma, mua, sda, sha, nda = stats(ia[k]); mb, mub, sdb, shb, ndb = stats(ib[k])
    print(f"\n{k}: points {A} {ca.get(k)} | {B} {cb.get(k)}")
    print(f"   {A}: bands/res/dtype {ma}; mean RGBN {np.round(mua,0)}; sd {np.round(sda,0)}; sharpness {sha:.1f}; NDVI {nda:.3f}")
    print(f"   {B}: bands/res/dtype {mb}; mean RGBN {np.round(mub,0)}; sd {np.round(sdb,0)}; sharpness {shb:.1f}; NDVI {ndb:.3f}")
