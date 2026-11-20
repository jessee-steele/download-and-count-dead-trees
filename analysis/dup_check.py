import sys, geopandas as gpd, numpy as np
for p in sys.argv[1:]:
    g = gpd.read_file(p)
    xy = np.c_[np.round(g.geometry.x, 3), np.round(g.geometry.y, 3)]
    u, c = np.unique(xy, axis=0, return_counts=True)
    dup = g[np.isin(np.arange(len(g)), [])]
    # conf equal among duplicates?
    key = xy[:, 0] * 1e7 + xy[:, 1]
    df = g.assign(k=key)
    d = df[df.duplicated("k", keep=False)]
    same_conf = d.groupby("k").conf.nunique().eq(1).mean() if len(d) else float("nan")
    print(f"{p.split('/')[-3]}: rows {len(g):,}, unique locations {len(u):,}, duplicated rows {len(g)-len(u):,}, "
          f"max copies {c.max()}, duplicates share conf: {same_conf:.3f}")
