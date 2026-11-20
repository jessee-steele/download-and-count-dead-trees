"""Prototype: correct dead-tree counts for position within the tile (centre-to-edge bias).

Usage: python poscorr_prototype.py ST_YEAR [--grid 24] [--sigma 1.0] [--min_pts 200] [--workers 8]

1. Reads every clipped md1 point file of the state-year (in parallel); position of each point
   in its own QQ cell as fx (0 = W, 1 = E), fy (0 = S, 1 = N).
2. Bias surface f(fx, fy) on a grid x grid lattice: for each tile with >= min_pts points, point
   density per bin / the tile's mean density; averaged over tiles (equal weight), Gaussian-
   smoothed (sigma in bins), clipped to [0.5, 2], scaled to mean 1 over the cell. Estimated
   separately for all points and for conf >= 0.5 points.
3. Cross-validation: surface from a random half of the tiles applied to the other half:
   held-out tile-normalised profile by distance to the nearest edge and the per-tile
   outer-500 m/rest ratio, before vs after; correlation of the two half-surfaces.
4. Each point gets weight 1 / f(fx, fy) (bilinear); weights summed on the existing hectare
   grid of hectares/hectares_<ST_YEAR>.tif. Writes, without touching the pipeline outputs,
   <ST_YEAR>/hectares_poscorr_test/hectares_<ST_YEAR>_poscorr.tif with bands
   n_trees, n_trees_poscorr, n_trees_conf50, n_trees_conf50_poscorr, covered_frac, forest_frac,
   acq_doy (n_trees from the existing file, checked against the points), plus the surfaces
   (CSV, PNG) and this log's tables.
5. Hectare-level check: mean n_trees of fully covered cells by distance to the nearest QQ
   line, before and after.
"""
import argparse
import importlib.machinery
import os
import sys
from multiprocessing import Pool

import numpy as np

PIPE = "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline"
R = "/scratch/rxv7nr/naip_pc"
M = 111_320.0
ap = argparse.ArgumentParser()
ap.add_argument("sy")
ap.add_argument("--grid", type=int, default=24)
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--min_pts", type=int, default=200)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--weighting", choices=["tile", "pooled", "strata"], default="tile",
                help="tile: equal weight per tile; pooled: weight by tile point count (matches hectare means); "
                     "strata: separate equal-weight surfaces for 3 tertiles of tile point density")
a = ap.parse_args()
G = a.grid
d_clip = f"{R}/{a.sy}/inference/points_clipped"
OUT = f"{R}/{a.sy}/hectares_poscorr_test" + ("" if a.weighting == "tile" else f"_{a.weighting}")


def load(sid):
    import geopandas as gpd
    from pyproj import Transformer
    clip = importlib.machinery.SourceFileLoader("clip", f"{PIPE}/06_clip_points.py").load_module()
    w, s, e, n = clip.qq_cell(sid)
    g = gpd.read_file(f"{d_clip}/{sid}.gpkg")
    if "md1" in g.columns:
        g = g[g.md1 == 1]
    if not len(g):
        return sid, None
    ll = g.to_crs(4269)
    lon, lat = ll.geometry.x.to_numpy(), ll.geometry.y.to_numpy()
    x, y = Transformer.from_crs(4269, 5070, always_xy=True).transform(lon, lat)
    kx = M * np.cos(np.radians((s + n) / 2))
    return sid, dict(fx=((lon - w) / (e - w)).astype(np.float32), fy=((lat - s) / (n - s)).astype(np.float32),
                     x=x, y=y, conf=g.conf.to_numpy(np.float32), W=(e - w) * kx, H=(n - s) * M)


def tile_grid(t, sel=None):
    fx, fy = (t["fx"], t["fy"]) if sel is None else (t["fx"][sel], t["fy"][sel])
    h = np.histogram2d(np.clip(fy, 0, 1 - 1e-9), np.clip(fx, 0, 1 - 1e-9), bins=G, range=[[0, 1], [0, 1]])[0]
    return h / (len(fx) / G ** 2)       # rows: fy (south -> north), cols: fx (west -> east)


def surface(tiles, conf50=False):
    from scipy.ndimage import gaussian_filter
    grids, wts = [], []
    for t in tiles:
        sel = t["conf"] >= 0.5 if conf50 else None
        n = len(t["fx"]) if sel is None else int(sel.sum())
        if n >= a.min_pts:
            grids.append(tile_grid(t, sel))
            wts.append(n if a.weighting == "pooled" else 1)
    S = np.average(grids, axis=0, weights=wts)
    S = gaussian_filter(S, a.sigma, mode="nearest")
    S = np.clip(S, 0.5, 2.0)
    return S / S.mean(), len(grids)


def density(t):
    return len(t["fx"]) / (t["W"] * t["H"] / 1e4)


def assign(train, target, key):
    """Give every target tile its surface(s) in t[key], t[key + '50'], estimated from train tiles
    (one global surface, or one per tile-density tertile with --weighting strata)."""
    if a.weighting != "strata":
        S, _ = surface(train)
        S50, _ = surface(train, conf50=True)
        for t in target:
            t[key], t[key + "50"] = S, S50
        return {"all": (S, S50)}
    cuts = np.percentile([density(t) for t in train if len(t["fx"]) >= a.min_pts], [100 / 3, 200 / 3])
    st = lambda t: int(np.searchsorted(cuts, density(t)))
    out = {}
    for k in range(3):
        tr_k = [t for t in train if st(t) == k]
        out[k] = (surface(tr_k)[0], surface(tr_k, conf50=True)[0])
    for t in target:
        t[key], t[key + "50"] = out[st(t)]
    return out


def interp(S, fx, fy):
    from scipy.interpolate import RegularGridInterpolator
    c = (np.arange(G) + 0.5) / G
    f = RegularGridInterpolator((c, c), S, bounds_error=False, fill_value=None)
    return f(np.c_[np.clip(fy, c[0], c[-1]), np.clip(fx, c[0], c[-1])])


DB = np.array([0, 100, 250, 500, 1000, 1500, 2000, 4000])


def edge_profile(tiles, S=None):
    """Tile-normalised density by distance to the nearest edge (mean over tiles), and the
    per-tile outer-500 m / rest ratio (geometric mean), with weights 1/S if S given."""
    prof, ratios = [], []
    for t in tiles:
        if len(t["fx"]) < a.min_pts:
            continue
        W, H = t["W"], t["H"]
        X, Y = t["fx"] * W, t["fy"] * H
        d = np.minimum.reduce([X, W - X, Y, H - Y])
        wt = np.ones(len(d)) if S is None else 1 / interp(t[S] if isinstance(S, str) else S, t["fx"], t["fy"])
        area = lambda q: max(W - 2 * q, 0) * max(H - 2 * q, 0)
        ba = np.array([area(p) - area(q) for p, q in zip(DB[:-1], DB[1:])])
        tot = wt.sum() / (W * H)
        prof.append(np.histogram(d, DB, weights=wt)[0] / np.maximum(ba, 1) / tot)
        o = wt[d < 500].sum() / ba[:3].sum()
        r = wt[d >= 500].sum() / ba[3:].sum()
        if o > 0 and r > 0:
            ratios.append(o / r)
    return np.mean(prof, 0), np.exp(np.mean(np.log(ratios)))


def show(S, title, k=6):
    """Coarse view (k x k block means), north at top."""
    b = G // k
    C = S[:b * k, :b * k].reshape(k, b, k, b).mean((1, 3))[::-1]
    print(f"   {title} (north at top, west at left; {k}x{k} block means of the {G}x{G} surface):")
    for row in C:
        print("     " + " ".join(f"{v:4.2f}" for v in row))


if __name__ == "__main__":
    import pandas as pd
    import rasterio
    os.makedirs(OUT, exist_ok=True)
    h7 = importlib.machinery.SourceFileLoader("h7", f"{PIPE}/07_aggregate_hectares.py").load_module()
    sids = sorted(f[:-5] for f in os.listdir(d_clip) if f.endswith(".gpkg") and not f.endswith(".part.gpkg"))
    with Pool(a.workers) as p:
        res = p.map(load, sids, chunksize=8)
    tiles = [t for _, t in res if t is not None]
    npts = sum(len(t["fx"]) for t in tiles)
    print(f"{a.sy}: {len(sids)} tiles, {len(tiles)} with points, {npts:,} md1 points; grid {G}x{G}, "
          f"sigma {a.sigma} bins, tiles used need >= {a.min_pts} points", flush=True)

    # ---- surfaces ----
    S, nS = surface(tiles)
    S50, nS50 = surface(tiles, conf50=True)
    strata = assign(tiles, tiles, "S")
    if a.weighting == "strata":
        cuts = np.percentile([density(t) for t in tiles if len(t["fx"]) >= a.min_pts], [100 / 3, 200 / 3])
        print(f"tile density tertile cuts: {cuts.round(2)} md1 points/ha")
        for k, (Sk, S50k) in strata.items():
            show(Sk, f"stratum {k} (density tertile {k + 1}), all points; range {Sk.min():.2f}-{Sk.max():.2f}")
    print(f"\n== Bias surface, all points ({nS} tiles): range {S.min():.2f}-{S.max():.2f}")
    show(S, "all points")
    print(f"== Bias surface, conf >= 0.5 ({nS50} tiles): range {S50.min():.2f}-{S50.max():.2f}")
    show(S50, "conf >= 0.5")
    np.savetxt(f"{OUT}/surface_{a.sy}.csv", S[::-1], delimiter=",", fmt="%.4f",
               header=f"rows north->south, cols west->east, {G}x{G} over the QQ cell; all md1 points")
    np.savetxt(f"{OUT}/surface_conf50_{a.sy}.csv", S50[::-1], delimiter=",", fmt="%.4f",
               header=f"rows north->south, cols west->east, {G}x{G}; conf>=0.5 points")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 4))
        for axi, (SS, t) in zip(ax, ((S, "all md1 points"), (S50, "conf >= 0.5"))):
            im = axi.imshow(SS, origin="lower", extent=[0, 1, 0, 1], cmap="RdBu_r", vmin=0.6, vmax=1.4)
            axi.set_title(f"{a.sy}: {t}")
            axi.set_xlabel("position in QQ cell, W -> E")
            axi.set_ylabel("S -> N")
        fig.colorbar(im, ax=ax, label="density / tile mean")
        fig.savefig(f"{OUT}/surface_{a.sy}.png", dpi=120, bbox_inches="tight")
    except Exception as ex:
        print(f"(no PNG: {ex})")

    # ---- cross-validation ----
    rng = np.random.default_rng(11)
    half = rng.random(len(tiles)) < 0.5
    TA = [t for t, h in zip(tiles, half) if h]
    TB = [t for t, h in zip(tiles, half) if not h]
    SA, _ = surface(TA)
    SB, _ = surface(TB)
    assign(TA, TB, "Scv")
    assign(TB, TA, "Scv")
    print(f"\n== Cross-validation (two random halves of the tiles: {len(TA)} / {len(TB)})")
    print(f"   correlation of the two half-surfaces: {np.corrcoef(SA.ravel(), SB.ravel())[0, 1]:.2f}")
    lab = " ".join(f"{p}-{q}" for p, q in zip(DB[:-1], DB[1:]))
    for name, Sx, Ty in (("A-surface(s) on B tiles", "Scv", TB), ("B-surface(s) on A tiles", "Scv", TA)):
        p0, r0 = edge_profile(Ty)
        p1, r1 = edge_profile(Ty, Sx)
        print(f"   {name}: density by distance to nearest edge ({lab} m)")
        print(f"     before: " + " ".join(f"{v:4.2f}" for v in p0) + f"   outer 500 m / rest x{r0:.3f}")
        print(f"     after : " + " ".join(f"{v:4.2f}" for v in p1) + f"   outer 500 m / rest x{r1:.3f}")

    # ---- apply on the hectare grid ----
    src_tif = f"{R}/{a.sy}/hectares/hectares_{a.sy}.tif"
    with rasterio.open(src_tif) as src:
        prof = src.profile
        old = src.read()
        desc = list(src.descriptions)
        tr = src.transform
    ny, nx = old.shape[1:]
    acc = {k: np.zeros(ny * nx) for k in ("n", "n_pc", "n50", "n50_pc")}
    for t in tiles:
        col = np.floor((t["x"] - tr.c) / tr.a).astype(np.int64)
        row = np.floor((t["y"] - tr.f) / tr.e).astype(np.int64)
        k = row * nx + col
        w = 1 / interp(t["S"], t["fx"], t["fy"])
        c50 = t["conf"] >= 0.5
        w50 = 1 / interp(t["S50"], t["fx"][c50], t["fy"][c50])
        acc["n"] += np.bincount(k, minlength=ny * nx)
        acc["n_pc"] += np.bincount(k, w, minlength=ny * nx)
        acc["n50"] += np.bincount(k[c50], minlength=ny * nx)
        acc["n50_pc"] += np.bincount(k[c50], w50, minlength=ny * nx)
    nold = old[desc.index("n_trees")]
    valid = np.isfinite(nold)
    same = np.array_equal(acc["n"].reshape(ny, nx)[valid], nold[valid]) and acc["n"].reshape(ny, nx)[~valid].sum() == 0
    print(f"\n== Hectare grid: recounted n_trees equals the pipeline raster: {same}")
    bands = ["n_trees", "n_trees_poscorr", "n_trees_conf50", "n_trees_conf50_poscorr", "covered_frac", "forest_frac", "acq_doy"]
    arr = np.full((len(bands), ny, nx), np.nan, np.float32)
    arr[0] = nold
    arr[1] = np.where(valid, acc["n_pc"].reshape(ny, nx), np.nan)
    arr[2] = old[desc.index("n_trees_conf50")]
    arr[3] = np.where(valid, acc["n50_pc"].reshape(ny, nx), np.nan)
    for i, b in enumerate(bands[4:], 4):
        arr[i] = old[desc.index(b)]
    prof.update(count=len(bands))
    outp = f"{OUT}/hectares_{a.sy}_poscorr.tif"
    with rasterio.open(outp + ".part.tif", "w", **prof) as dst:
        dst.write(arr)
        dst.descriptions = tuple(bands)
        h7.write_band_stats(dst, arr)
        dst.update_tags(PEAK_MIN_DISTANCE="1", POSCORR=f"1/f(fx,fy); weighting {a.weighting}; grid {G}, sigma {a.sigma}, tiles {nS}/{nS50}; "
                                                       f"surfaces in surface_{a.sy}.csv / surface_conf50_{a.sy}.csv")
    os.replace(outp + ".part.tif", outp)
    tot0, tot1 = np.nansum(arr[0]), np.nansum(arr[1])
    print(f"   total trees {tot0:,.0f} -> {tot1:,.0f} (x{tot1 / tot0:.3f}); conf>=0.5 {np.nansum(arr[2]):,.0f} -> "
          f"{np.nansum(arr[3]):,.0f} (x{np.nansum(arr[3]) / np.nansum(arr[2]):.3f})")
    print(f"   wrote {outp}")

    # ---- hectare-level check: distance to nearest QQ line ----
    from pyproj import Transformer
    cov = arr[4]
    ok = cov >= 0.999
    r, c = np.nonzero(ok)
    X = tr.c + (c + 0.5) * tr.a
    Y = tr.f + (r + 0.5) * tr.e
    lon, lat = Transformer.from_crs(5070, 4269, always_xy=True).transform(X, Y)
    QQ = 0.0625
    dlat = np.abs(lat / QQ - np.round(lat / QQ)) * QQ * M
    dlon = np.abs(lon / QQ - np.round(lon / QQ)) * QQ * M * np.cos(np.radians(lat))
    d = np.minimum(dlat, dlon)
    v0, v1 = arr[0][ok], arr[1][ok]
    print("\n== Fully covered hectares: mean n_trees by distance of the cell centre to the nearest QQ line")
    print(f"   {'distance':>12s} {'cells':>10s} {'before':>7s} {'after':>7s}")
    edges = [0, 50, 100, 250, 500, 1000, 1500, 2000, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        if m.any():
            print(f"   {lo:5.0f}-{hi if hi < 1e8 else 'inf':>5} m {m.sum():10,d} {v0[m].mean():7.2f} {v1[m].mean():7.2f}")
    for name, dd in (("W/E (N-S lines)", dlon), ("S/N (E-W lines)", dlat)):
        near, far = dd < 250, dd >= 1500
        print(f"   {name}: within 250 m / >= 1500 m: before {v0[near].mean() / v0[far].mean():.3f}, "
              f"after {v1[near].mean() / v1[far].mean():.3f}")
