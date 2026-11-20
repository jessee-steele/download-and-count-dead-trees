"""Compare the PC and EE 1 m versions of one NAIP tile, their split1 detections, and training patch sharpness."""
import glob
import numpy as np
import rasterio
import geopandas as gpd
from scipy.spatial import cKDTree
from scipy.ndimage import laplace

SID = "m_3610301_ne_13_060_20210708"
PC = f"/scratch/rxv7nr/naip_pc/CO_2021/tiles/{SID}.tif"
EE = f"/scratch/rxv7nr/naip/CO_2021/tiles/{SID}.tif"
NATIVE_NOTE = "native 0.6 m"


def sharp(a):
    """Mean |Laplacian| over valid pixels: higher = sharper / more pixel-level detail."""
    a = a.astype(np.float32)
    lap = np.abs(laplace(a))[1:-1, 1:-1]
    valid = (a[1:-1, 1:-1] > 0)
    return float(lap[valid].mean())


with rasterio.open(PC) as p, rasterio.open(EE) as e:
    print("PC bounds", p.bounds, "\nEE bounds", e.bounds)
    # common window in map coordinates (both grids are 1 m, integer-aligned)
    left, right = max(p.bounds.left, e.bounds.left), min(p.bounds.right, e.bounds.right)
    bottom, top = max(p.bounds.bottom, e.bounds.bottom), min(p.bounds.top, e.bounds.top)
    wp = rasterio.windows.from_bounds(left, bottom, right, top, p.transform).round_offsets().round_lengths()
    we = rasterio.windows.from_bounds(left, bottom, right, top, e.transform).round_offsets().round_lengths()
    print("common window PC", wp, "EE", we)
    A = p.read(window=wp).astype(np.int16)
    B = e.read(window=we).astype(np.int16)
valid = (A > 0).all(0) & (B > 0).all(0)
print(f"valid common pixels: {valid.sum():,}")
print("band | PC mean  EE mean | PC std  EE std | mean|diff| | corr | sharpness PC  EE")
for b, name in enumerate("RGBN"):
    x, y = A[b][valid].astype(np.float32), B[b][valid].astype(np.float32)
    print(f"  {name}  | {x.mean():6.1f} {y.mean():6.1f} | {x.std():5.1f} {y.std():5.1f} | {np.abs(x - y).mean():6.2f} | "
          f"{np.corrcoef(x, y)[0, 1]:.4f} | {sharp(A[b]):6.2f} {sharp(B[b]):6.2f}")

# is the EE version shifted relative to PC? test small offsets on band R
best = []
r = A[0].astype(np.float32); s = B[0].astype(np.float32)
H, W = r.shape
c = slice(200, H - 200), slice(200, W - 200)
for dy in (-2, -1, 0, 1, 2):
    for dx in (-2, -1, 0, 1, 2):
        sh = np.roll(np.roll(s, dy, 0), dx, 1)
        best.append((np.abs(r[c] - sh[c]).mean(), dy, dx))
best.sort()
print("R-band mean|diff| by EE shift (dy,dx), best 4:", [(round(v, 2), dy, dx) for v, dy, dx in best[:4]])

# detections from split1 on each version
pts = {}
for k in ("pc", "ee"):
    g = gpd.read_file(f"/scratch/rxv7nr/naip_pc/CO_2021/inference_check_split1_{k}/points/{SID}.gpkg")
    pts[k] = (np.c_[g.geometry.x, g.geometry.y], g["conf"].to_numpy())
    print(f"split1 {k}: {len(g)} points, conf median {np.median(g['conf']):.3f}")
(xp, cp), (xe, ce) = pts["pc"], pts["ee"]
for tol in (1.5, 3.0):
    d_pe, _ = cKDTree(xe).query(xp)
    d_ep, _ = cKDTree(xp).query(xe)
    print(f"within {tol} m: {np.mean(d_pe <= tol):.1%} of PC points have an EE point; "
          f"{np.mean(d_ep <= tol):.1%} of EE points have a PC point")
d_ep, _ = cKDTree(xp).query(xe)
extra = ce[d_ep > 3.0]
print(f"EE-only points (>3 m from any PC point): {len(extra)}, conf quartiles {np.percentile(extra, [25, 50, 75]).round(3)}")
d_pe, _ = cKDTree(xe).query(xp)
print(f"PC-only points: {(d_pe > 3).sum()}, conf quartiles {np.percentile(cp[d_pe > 3], [25, 50, 75]).round(3)}")

# training patch sharpness (all patches are 257x257, 1 m, EPSG:5070)
fs = sorted(glob.glob("/home/rxv7nr/us-tree-detection-geo-share/input_data/images/*.tif"))
vals = {}
for f in fs:
    key = "_".join(f.rsplit("/", 1)[1].split("_")[2:4])
    with rasterio.open(f) as src:
        vals.setdefault(key, []).append(sharp(src.read(1)))
allv = np.concatenate([v for v in vals.values()])
print(f"\nTraining patches R-band sharpness: all {len(allv)} median {np.median(allv):.2f} "
      f"(IQR {np.percentile(allv, 25):.2f}-{np.percentile(allv, 75):.2f})")
for key in ("CO_2021", "CO_2019", "CO_2017", "CO_2015", "OR_2022", "CA_2022", "NM_2022"):
    if key in vals:
        print(f"  {key}: n={len(vals[key])} median {np.median(vals[key]):.2f}")

# same metric on 257x257 blocks of the two tile versions, for a like-for-like comparison
blk = []
for i in range(300, H - 557, 600):
    for j in range(300, W - 557, 600):
        blk.append((sharp(A[0][i:i + 257, j:j + 257]), sharp(B[0][i:i + 257, j:j + 257])))
blk = np.array(blk)
print(f"257 px blocks of this tile ({len(blk)}): R sharpness median PC {np.median(blk[:, 0]):.2f}, EE {np.median(blk[:, 1]):.2f}")
