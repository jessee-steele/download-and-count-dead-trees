"""Re-download the first tile of AZ 2023 (0.3 m) and OR 2011 (1 m) chunk 0; check the
pipeline's 1 m output against a fresh resample (and, for 1 m, against the native pixels);
report resample time and peak memory."""
import importlib.util, os, resource, sys, time
import numpy as np, rasterio
PIPE = os.path.expanduser("~/download-and-count-dead-trees/download_naip_from_pc/pipeline")
sys.path.insert(0, PIPE)
spec = importlib.util.spec_from_file_location("dl", os.path.join(PIPE, "02_download_tiles.py"))
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
import pc_common as pc
for st, yr in (("AZ", 2023), ("OR", 2011)):
    p = pc.paths(pc.DEFAULT_ROOT, st, yr)
    r = pc.load_download_list(p["manifest"]).iloc[0]
    sid, out = r.system_index, pc.tile_path(p["tiles"], r.system_index)
    chk = os.path.join(p["base"], "_check"); os.makedirs(chk, exist_ok=True)
    native, again = os.path.join(chk, sid + ".native.tif"), os.path.join(chk, sid + ".tif")
    dl.download(r.href, native)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.time(); dl.resample(native, again, 1.0, "ee_bilinear", 4); dt = time.time() - t
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with rasterio.open(native) as n, rasterio.open(out) as o, rasterio.open(again) as a:
        print(f"{st} {yr} {sid}: native {n.res[0]} m {n.width}x{n.height} ({os.path.getsize(native)/1e9:.2f} GB); "
              f"output {o.width}x{o.height}; resample {dt:.1f}s; peak memory {rss/1e6:.2f} GB (before resample {rss0/1e6:.2f} GB)")
        same = all(np.array_equal(o.read(b), a.read(b)) for b in range(1, 5))
        print(f"   pipeline output identical to a fresh resample: {same}")
        if abs(n.res[0] - 1.0) < 1e-9:
            ident = (n.width, n.height) == (o.width, o.height) and n.transform == o.transform and \
                    all(np.array_equal(n.read(b), o.read(b)) for b in range(1, 5))
            print(f"   1 m output pixel-identical to native (values and grid): {ident}")
    os.remove(native); os.remove(again); os.rmdir(chk)
