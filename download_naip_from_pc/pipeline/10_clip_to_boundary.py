#!/usr/bin/env python3
"""
Step 10 (PC) - Clip a hectare map (e.g. the step-9 merge) to a boundary polygon.

Cells outside the boundary become NaN (all bands) and the raster is cropped to the
boundary's extent, snapped outwards to the 100 m grid so cells stay on the same grid.
A cell is kept if it touches the boundary (all_touched), so border and coastal cells are
not lost; use --centre to keep only cells whose centre is inside.
Band names and dataset tags are kept; exact GDAL band statistics are recomputed.
Works in strips of rows (bounded memory).

Defaults: input <root>/_merged/hectares_merged_md1.tif,
boundary <root>/_reference/state_boundaries/target_states_cb2025_dissolved_5070.shp,
output <input stem>_clipped.tif. Run through sbatch (jobs/clip_boundary.sbatch).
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
    ap.add_argument("--boundary", default="")
    ap.add_argument("--output", default="")
    ap.add_argument("--centre", action="store_true", help="Keep cells whose centre is inside (default: any touching cell)")
    ap.add_argument("--strip_rows", type=int, default=1000)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.windows import Window, from_bounds

    inp = a.input or os.path.join(a.root, "_merged", "hectares_merged_md1.tif")
    bnd = a.boundary or os.path.join(a.root, "_reference", "state_boundaries", "target_states_cb2025_dissolved_5070.shp")
    out = a.output or inp[:-4] + "_clipped.tif"
    if os.path.exists(out) and not a.overwrite:
        sys.exit(f"{out} exists; use --overwrite")

    t0 = time.time()
    with rasterio.open(inp) as src:
        g = gpd.read_file(bnd)
        if g.crs is None or g.crs.to_epsg() != src.crs.to_epsg():
            g = g.to_crs(src.crs)
        geom = g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union
        res = src.transform.a
        l, b, r, t = geom.bounds
        l, b = np.floor(l / res) * res, np.floor(b / res) * res
        r, t = np.ceil(r / res) * res, np.ceil(t / res) * res
        # crop window: boundary bounds intersected with the raster
        win = from_bounds(l, b, r, t, src.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, src.width, src.height))
        W, H = int(win.width), int(win.height)
        tr = src.window_transform(win)
        prof = src.profile.copy()
        prof.update(width=W, height=H, transform=tr, bigtiff="YES")
        nb = src.count
        print(f"{inp}\n  -> {out}\nboundary {bnd} ({len(g)} feature(s)); crop {src.width}x{src.height} -> {W}x{H} cells; "
              f"keep {'cells whose centre is inside' if a.centre else 'cells touching the boundary'}", flush=True)
        st = dict(n=np.zeros(nb, np.int64), s=np.zeros(nb), q=np.zeros(nb),
                  mn=np.full(nb, np.inf), mx=np.full(nb, -np.inf))
        kept_before = kept_after = 0
        n_idx = list(src.descriptions).index("n_trees") + 1 if "n_trees" in src.descriptions else 1
        tmp = out + ".part.tif"
        with rasterio.open(tmp, "w", **prof) as dst:
            for rs in range(0, H, a.strip_rows):
                h = min(a.strip_rows, H - rs)
                w_in = Window(win.col_off, win.row_off + rs, W, h)
                x = src.read(window=w_in)
                outside = geometry_mask([geom], out_shape=(h, W), transform=src.window_transform(w_in),
                                        all_touched=not a.centre)
                kept_before += int(np.isfinite(x[n_idx - 1]).sum())
                x[:, outside] = np.nan
                kept_after += int(np.isfinite(x[n_idx - 1]).sum())
                dst.write(x, window=Window(0, rs, W, h))
                for k in range(nb):
                    f = x[k][np.isfinite(x[k])]
                    if f.size:
                        st["n"][k] += f.size
                        st["s"][k] += f.sum(dtype=np.float64)
                        st["q"][k] += np.square(f, dtype=np.float64).sum()
                        st["mn"][k] = min(st["mn"][k], f.min())
                        st["mx"][k] = max(st["mx"][k], f.max())
            dst.descriptions = src.descriptions
            dst.update_tags(**src.tags())
            dst.update_tags(CLIPPED_TO=os.path.basename(bnd), CLIP_RULE="centre inside" if a.centre else "all touched")
            for k in range(nb):
                if st["n"][k]:
                    m = st["s"][k] / st["n"][k]
                    sd = np.sqrt(max(st["q"][k] / st["n"][k] - m * m, 0))
                    dst.update_tags(k + 1, STATISTICS_MINIMUM=f"{st['mn'][k]:.6g}", STATISTICS_MAXIMUM=f"{st['mx'][k]:.6g}",
                                    STATISTICS_MEAN=f"{m:.6g}", STATISTICS_STDDEV=f"{sd:.6g}",
                                    STATISTICS_VALID_PERCENT=f"{100.0 * st['n'][k] / (W * H):.4g}")
        os.replace(tmp, out)
    print(f"cells with a value inside the crop: {kept_before:,} -> kept {kept_after:,} "
          f"(removed {kept_before - kept_after:,} outside the boundary)", flush=True)
    with rasterio.open(out) as o:
        d = list(o.descriptions)
    for name in ("n_trees", "n_trees_conf50"):
        if name in d:
            print(f"  {name}: total {st['s'][d.index(name)]:,.0f}", flush=True)
    print(f"Wrote {out} ({os.path.getsize(out) / 1e9:.2f} GB) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
