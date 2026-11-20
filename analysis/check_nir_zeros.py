"""Are the NIR-only zero pixels of a tile real dark water/shadow, or missing data?

Usage: python check_nir_zeros.py tile.tif [tile.tif ...]
For each tile: pixels with NIR == 0 but R, G, B > 0 ("NIR-only zeros"). Reports their share,
their R, G, B levels vs the rest of the tile, how clumped they are (connected regions: water
bodies are large blobs; a dropped band strip is a straight-edged block), the bounding box of
the largest region, and whether the zeros form full rows/columns (a sign of a missing strip).
"""
import sys

import numpy as np
import rasterio
from scipy import ndimage

for path in sys.argv[1:]:
    with rasterio.open(path) as s:
        x = s.read()
    rgb_ok = np.all(x[:3] > 0, axis=0)
    z = rgb_ok & (x[3] == 0)
    other = rgb_ok & (x[3] > 0)
    n = z.sum()
    print(f"\n== {path.split('/')[-1]}: {x.shape[2]}x{x.shape[1]} px; NIR-only zeros {n:,} ({n / rgb_ok.sum():.3%} of valid px)")
    if not n:
        continue
    for lab, m in (("NIR-only zero px", z), ("other valid px", other)):
        r, g, b = (x[i][m].astype(float) for i in range(3))
        print(f"   {lab:16s}: mean R {r.mean():5.1f} G {g.mean():5.1f} B {b.mean():5.1f}; brightness p10/p50/p90 "
              f"{np.percentile((r + g + b) / 3, [10, 50, 90]).round(0)}; B > R share {np.mean(b > r):.2f}")
    near = other & (x[3] < 10)
    print(f"   valid px with NIR 1-9 (near zero): {near.sum():,}  -> zeros sit at the dark end of a continuum: "
          f"{'yes' if near.sum() > 0.1 * n else 'no'}")
    lab_, k = ndimage.label(z)
    sizes = np.bincount(lab_.ravel())[1:]
    big = np.sort(sizes)[::-1]
    print(f"   connected regions: {k:,}; largest {big[:5].tolist()} px; share of zeros in regions >= 1000 px: "
          f"{big[big >= 1000].sum() / n:.2f}")
    i = np.argmax(sizes) + 1
    rr, cc = np.nonzero(lab_ == i)
    h, w = np.ptp(rr) + 1, np.ptp(cc) + 1
    print(f"   largest region bbox {h}x{w} px, fill {sizes[i - 1] / (h * w):.2f} (a rectangular strip would be ~1.00)")
    full_rows = np.sum(z.sum(1) >= 0.95 * rgb_ok.sum(1).clip(min=1))
    full_cols = np.sum(z.sum(0) >= 0.95 * rgb_ok.sum(0).clip(min=1))
    print(f"   rows / columns that are almost entirely NIR-only zeros: {full_rows} / {full_cols}")
