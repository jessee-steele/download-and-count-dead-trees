"""Check every downloaded CO 2021 tile: its quarter-quad cell (from the name) lies inside the image."""
import glob, importlib.util, os, sys
P = os.path.expanduser("~/download-and-count-dead-trees/download_naip_from_pc/pipeline"); sys.path.insert(0, P)
s = importlib.util.spec_from_file_location("c", P + "/06_clip_points.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
fs = sorted(glob.glob("/scratch/rxv7nr/naip_pc/CO_2021/tiles/m_*.tif"))
res = []
for f in fs:
    sid = os.path.basename(f)[:-4]
    res.append((m.min_buffer_m(f, m.qq_cell(sid)), sid))
res.sort()
from collections import Counter
print(f"{len(res)} tiles; quarters {Counter(r[1].split('_')[2] for r in res)}; quads {len(set(r[1][2:9] for r in res))}")
print("smallest buffers (m):", [(round(b), s) for b, s in res[:5]])
print("largest buffers (m):", [(round(b), s) for b, s in res[-3:]])
print("tiles whose cell is NOT inside the image:", sum(b < 0 for b, _ in res))
