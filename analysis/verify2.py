import sys, geopandas as gpd, numpy as np
dual, f2, f1 = (gpd.read_file(p) for p in sys.argv[1:4])
def S(g): return set(map(tuple, np.c_[np.round(g.geometry.x, 3), np.round(g.geometry.y, 3)]))
for col, ref in (("md1", f1), ("md2", f2)):
    a, b = S(dual[dual[col] == 1]), S(ref)
    print("conf dtypes", dual.conf.dtype, ref.conf.dtype); print(f"{col}: dual {len(a):,} unique vs reference {len(b):,} unique; only in dual {len(a-b)}, only in reference {len(b-a)}")
    if a != b:
        d = np.array(sorted(a ^ b)); print("   e.g.", d[:4])
