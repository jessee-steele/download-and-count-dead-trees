"""Unit test: 08_confidence_stats.grouped_stats_packed vs pandas groupby (mean, median, std, quantiles)."""
import importlib.util, sys, numpy as np, pandas as pd
sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location("s8", "/home/rxv7nr/download-and-count-dead-trees/download_naip_from_pc/pipeline/08_confidence_stats.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng = np.random.default_rng(0)
N = 2_000_000
cells = rng.integers(0, 300_000_000, size=50_000)[rng.integers(0, 50_000, N)]       # repeated cells, many singletons too
conf = np.round(rng.uniform(0.35, 1.0, N), 3).astype(np.float32)                      # rounding -> ties
cells = np.r_[cells, 299_999_999, 1]; conf = np.r_[conf, np.float32(0.35), np.float32(1.0)]
c, st = m.grouped_stats_packed(m.pack(cells, conf), m.STATS)
df = pd.DataFrame({"c": cells, "v": conf.astype(np.float64)})
g = df.groupby("c")["v"]
ref = pd.DataFrame({"n": g.size(), "mean": g.mean(), "std": g.std(ddof=0), "min": g.min(), "max": g.max(),
                    "median": g.median(), "p10": g.quantile(0.1), "p90": g.quantile(0.9)}).loc[c]
for k in ["n", "mean", "std", "min", "max", "median", "p10", "p90"]:
    d = np.nanmax(np.abs(st[k] - ref[k].to_numpy()))
    print(f"{k:7s} max |diff| {d:.2e}  {'OK' if d < 1e-6 else 'MISMATCH'}")
print(f"{len(c):,} cells, {N:,} points")
