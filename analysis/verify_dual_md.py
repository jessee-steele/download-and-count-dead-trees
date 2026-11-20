"""Check a dual (md1+md2) point file against single-setting runs: same locations and conf."""
import sys
import geopandas as gpd
import numpy as np
dual, f2, f1 = (gpd.read_file(p) for p in sys.argv[1:4])
print("dual columns:", list(dual.columns), "rows", len(dual), "crs", dual.crs.to_epsg())
def rows(g):
    return sorted(map(tuple, np.c_[np.round(g.geometry.x, 3), np.round(g.geometry.y, 3), np.round(g.conf, 6)]))
ok = True
for col, ref, lab in [("md1", f1, "test run min_distance 1"), ("md2", f2, "pipeline run min_distance 2")]:
    same = rows(dual[dual[col] == 1]) == rows(ref)
    ok &= same
    print(f"{col}: {int((dual[col] == 1).sum()):,} points vs {len(ref):,} in {lab}; identical (x, y, conf): {same}")
print("both:", int(((dual.md1 == 1) & (dual.md2 == 1)).sum()), "md1 only:", int(((dual.md1 == 1) & (dual.md2 == 0)).sum()),
      "md2 only:", int(((dual.md1 == 0) & (dual.md2 == 1)).sum()))
# step 7 selection helper
import importlib.machinery
h7 = importlib.machinery.SourceFileLoader("h7", sys.argv[4]).load_module()
print("select md1:", len(h7.select_min_distance(dual, 1)), " md2:", len(h7.select_min_distance(dual, 2)),
      " legacy file md2:", len(h7.select_min_distance(f2, 2)))
try:
    h7.select_min_distance(f2, 1, "legacy")
    print("ERROR: legacy file accepted for md1"); ok = False
except SystemExit as e:
    print("legacy file for md1 refused as expected:", e)
print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
