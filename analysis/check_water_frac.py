"""Review of water_frac (step 13) against the merged clipped hectare map: consistency with
forest_frac (same NLCD 2008 image, so forest + water <= 1) and dead trees in watery cells."""
import numpy as np, rasterio
R = "/scratch/rxv7nr/naip_pc/_merged"
with rasterio.open(f"{R}/hectares_merged_md1_clipped.tif") as h, rasterio.open(f"{R}/water_frac_hectares_merged_md1_clipped.tif") as w:
    assert h.transform == w.transform and h.shape == w.shape
    d = list(h.descriptions)
    acc = {}
    for _, win in h.block_windows(1):
        n = h.read(d.index("n_trees") + 1, window=win); n50 = h.read(d.index("n_trees_conf50") + 1, window=win)
        ff = h.read(d.index("forest_frac") + 1, window=win); wf = w.read(1, window=win)
        ok = np.isfinite(n) & np.isfinite(wf)
        for k, v in (("n", n), ("n50", n50), ("ff", ff), ("wf", wf)):
            acc.setdefault(k, []).append(v[ok])
a = {k: np.concatenate(v) for k, v in acc.items()}
s = a["ff"] + a["wf"]
fin = np.isfinite(s)
print(f"cells {len(a['n']):,}; forest_frac + water_frac > 1.01: {np.mean(s[fin] > 1.01):.5f} of cells (max {s[fin].max():.3f})")
tot, tot50 = a["n"].sum(), a["n50"].sum()
print(f"dead trees total {tot:,.0f} (conf>=0.5 {tot50:,.0f})")
print(f"{'water_frac':>12s} {'cells':>11s} {'share cells':>11s} {'trees':>13s} {'share trees':>11s} {'trees/ha':>9s} {'conf50 share':>12s}")
for lo, hi in ((0, 1e-9), (1e-9, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.999), (0.999, 1.01)):
    m = (a["wf"] >= lo) & (a["wf"] < hi)
    print(f"  [{lo:.3g},{hi:.3g}) {m.sum():11,d} {m.mean():11.4f} {a['n'][m].sum():13,.0f} {a['n'][m].sum() / tot:11.4f} "
          f"{a['n'][m].mean():9.2f} {a['n50'][m].sum() / max(a['n'][m].sum(), 1):12.3f}")
for t in (0.25, 0.5, 0.75, 0.999):
    m = a["wf"] >= t
    print(f"mask water_frac >= {t}: removes {m.sum():,} cells ({m.mean():.3%}) and {a['n'][m].sum():,.0f} trees ({a['n'][m].sum() / tot:.3%})")
