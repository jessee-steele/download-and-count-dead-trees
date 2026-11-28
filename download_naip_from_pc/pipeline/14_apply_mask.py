#!/usr/bin/env python3
"""
Step 14 (PC) - Mask cells of a 100 m hectare map with a fraction layer (default: water).

Sets every band of --input to NaN (no data) where the --mask band is >= --threshold (or, with
--below, where it is < --threshold, e.g. a forest share: drop cells that were not mostly forest), and writes
a new map; the input is not changed. The mask band itself is appended (so the masked share is
visible next to the counts) and the rule is stored in the file's tags.

Defaults: input  <root>/_merged/hectares_merged_md1_clipped.tif
          mask   <root>/_merged/water_frac_hectares_merged_md1_clipped.tif, band water_frac (step 13)
          threshold 0.75 (user's choice, 2026-11-20: a hectare that is >= 75% NLCD 2008 open water)
          output <input stem>_watermasked.tif (suffix from --suffix)
Input and mask must be on the same grid (same transform and size; e.g. step 13 run with the
input as template). Cells where the mask is NaN are kept. Works in strips of rows.
Run through sbatch (jobs/apply_mask.sbatch / ./submit.sh mask ...).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_common as pc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=pc.DEFAULT_ROOT)
    ap.add_argument("--input", default="")
    ap.add_argument("--mask", default="")
    ap.add_argument("--band", default="water_frac", help="Band of --mask to threshold")
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--suffix", default="_watermasked")
    ap.add_argument("--strip_rows", type=int, default=1000)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--below", action="store_true", help="Mask where the band is < --threshold instead of >=")
    a = ap.parse_args()

    import numpy as np
    import rasterio
    from rasterio.windows import Window

    inp = a.input or os.path.join(a.root, "_merged", "hectares_merged_md1_clipped.tif")
    msk = a.mask or os.path.join(a.root, "_merged", f"water_frac_{os.path.splitext(os.path.basename(inp))[0]}.tif")
    out = os.path.splitext(inp)[0] + a.suffix + ".tif"
    OP = "<" if a.below else ">="
    if os.path.exists(out) and not a.overwrite:
        sys.exit(f"{out} exists; use --overwrite")
    t0 = time.time()
    with rasterio.open(inp) as src, rasterio.open(msk) as m:
        if src.transform != m.transform or src.shape != m.shape or src.crs != m.crs:
            sys.exit(f"{inp} and {msk} are not on the same grid")
        mb = list(m.descriptions).index(a.band) + 1
        names = list(src.descriptions) + [a.band]
        nb = len(names)
        prof = src.profile.copy()
        prof.update(count=nb, dtype="float32", nodata=np.nan, bigtiff="IF_SAFER")
        st = dict(n=np.zeros(nb, np.int64), s=np.zeros(nb), q=np.zeros(nb), mn=np.full(nb, np.inf), mx=np.full(nb, -np.inf))
        di = names.index("n_trees") if "n_trees" in names else None
        d50 = names.index("n_trees_conf50") if "n_trees_conf50" in names else None
        cells_masked = cells_kept = 0
        trees_masked = trees50_masked = 0.0
        tmp = out + ".part.tif"
        print(f"{inp}\n  mask {msk} band {a.band} {OP} {a.threshold}\n  -> {out}", flush=True)
        with rasterio.open(tmp, "w", **prof) as dst:
            for r0 in range(0, src.height, a.strip_rows):
                h = min(a.strip_rows, src.height - r0)
                win = Window(0, r0, src.width, h)
                x = src.read(window=win).astype(np.float32)
                w = m.read(mb, window=win).astype(np.float32)
                has = np.isfinite(x[0])
                cut = has & np.isfinite(w) & ((w < a.threshold) if a.below else (w >= a.threshold))
                cells_masked += int(cut.sum())
                cells_kept += int((has & ~cut).sum())
                if di is not None:
                    trees_masked += float(np.nansum(x[di][cut]))
                if d50 is not None:
                    trees50_masked += float(np.nansum(x[d50][cut]))
                x[:, cut] = np.nan
                o = np.concatenate([x, np.where(has, w, np.nan)[None]], axis=0)
                dst.write(o, window=win)
                for b in range(nb):
                    f = o[b][np.isfinite(o[b])]
                    if f.size:
                        st["n"][b] += f.size; st["s"][b] += f.sum(dtype=np.float64)
                        st["q"][b] += np.square(f, dtype=np.float64).sum()
                        st["mn"][b] = min(st["mn"][b], f.min()); st["mx"][b] = max(st["mx"][b], f.max())
            dst.descriptions = tuple(names)
            for b in range(nb):
                if st["n"][b]:
                    mu = st["s"][b] / st["n"][b]
                    dst.update_tags(b + 1, STATISTICS_MINIMUM=f"{st['mn'][b]:.6g}", STATISTICS_MAXIMUM=f"{st['mx'][b]:.6g}",
                                    STATISTICS_MEAN=f"{mu:.6g}", STATISTICS_STDDEV=f"{np.sqrt(max(st['q'][b] / st['n'][b] - mu * mu, 0)):.6g}",
                                    STATISTICS_VALID_PERCENT=f"{100.0 * st['n'][b] / (src.width * src.height):.4g}")
            dst.update_tags(**{k: v for k, v in src.tags().items() if not k.startswith("STATISTICS")})
            dst.update_tags(MASK=f"{os.path.basename(msk)}:{a.band} {OP} {a.threshold} -> NaN (all bands except {a.band})")
        os.replace(tmp, out)
    print(f"cells masked {cells_masked:,}; kept {cells_kept:,}", flush=True)
    if di is not None:
        kept = st["s"][di]
        print(f"dead trees removed {trees_masked:,.0f} (conf>=0.5 {trees50_masked:,.0f}); remaining {kept:,.0f}"
              + (f" (conf>=0.5 {st['s'][d50]:,.0f})" if d50 is not None else ""), flush=True)
    print(f"Wrote {out} ({os.path.getsize(out) / 1e6:.0f} MB) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
