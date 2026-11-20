"""Can the Landsat scenes that were skipped as unreadable be read now? Tries each asset once."""
import sys, rasterio, planetary_computer, pystac_client
ids = sys.argv[1:]
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
for sid in ids:
    items = list(cat.search(collections=["landsat-c2-l2"], ids=[sid]).items())
    if not items:
        print(sid, "NOT FOUND in STAC"); continue
    it = items[0]
    res = []
    for a in ("red", "nir08", "qa_pixel"):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(it.assets[a].href) as s:
                s.read(1, window=((0, 64), (0, 64)))
            res.append(f"{a}:ok")
        except Exception as e:
            res.append(f"{a}:FAIL({str(e).split(':')[-1].strip()[:60]})")
    print(sid, " ".join(res), flush=True)
