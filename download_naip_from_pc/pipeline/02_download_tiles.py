#!/usr/bin/env python3
"""
Step 2 (PC) - Download one chunk of a state-year manifest (one SLURM array task).

Chunk N = rows [N*chunk_size, (N+1)*chunk_size) of the manifest's download list,
sorted by system_index. Each tile is:
  1. skipped if tiles/<system_index>.tif already exists (only validated files get that name);
  2. downloaded at native resolution from Planetary Computer (signed URL) to tiles/_native/;
  3. resampled on this node to --scale m (same CRS, grid anchored at the image's
     top-left corner) into tiles/<system_index>.part.tif;
  4. validated (readable, 3-4 uint8 bands, expected pixel size, consistent NoData);
  5. renamed to tiles/<system_index>.tif; the native file is deleted.
Every outcome is appended to ledger/chunk_<N>.csv. Rerunning a chunk is safe.
No Earth Engine use.
"""

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_common as pc  # noqa: E402

RETRYABLE = ("timed out", "timeout", "connection", "temporarily", "reset", "broken pipe",
             "incomplete", "403", "409", "429", "500", "502", "503", "504", "server")


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--chunk", type=int, required=True, help="Chunk number (SLURM_ARRAY_TASK_ID)")
    p.add_argument("--chunk_size", type=int, required=True)
    p.add_argument("--root", default=pc.DEFAULT_ROOT)
    p.add_argument("--scale", type=float, default=1.0, help="Output pixel size in metres")
    p.add_argument("--resampling", default="bilinear", choices=["nearest", "bilinear", "cubic", "average"])
    p.add_argument("--max_retries", type=int, default=6)
    p.add_argument("--threads", type=int, default=4, help="GDAL threads for resampling")
    return p.parse_args()


def download(href, dest):
    """Stream a signed blob to dest; verify the byte count. Returns bytes written."""
    import planetary_computer
    import requests
    url = planetary_computer.sign_url(href)          # caches SAS tokens and renews them when they expire
    tmp = dest + ".dl"
    with requests.get(url, stream=True, timeout=(30, 300)) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code} for {href.rsplit('/', 1)[-1]}")
        expected = int(r.headers.get("Content-Length", 0))
        n = 0
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk_size=8 << 20):
                f.write(block)
                n += len(block)
    if expected and n != expected:
        os.remove(tmp)
        raise RuntimeError(f"incomplete download: {n} of {expected} bytes")
    os.replace(tmp, dest)
    return n


def resample(native, out, scale, resampling, threads):
    """Resample native -> scale m in the image's own CRS, streaming block by block."""
    import rasterio
    from rasterio import shutil as rio_shutil
    from rasterio.enums import ColorInterp, Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    with rasterio.Env(GDAL_NUM_THREADS=str(threads)):
        with rasterio.open(native) as src:
            left, bottom, right, top = src.bounds
            width = int(round((right - left) / scale))
            height = int(round((top - bottom) / scale))
            with WarpedVRT(src, crs=src.crs, transform=from_origin(left, top, scale, scale),
                           width=width, height=height, resampling=Resampling[resampling],
                           nodata=0, warp_mem_limit=512, num_threads=threads) as vrt:
                # dtype (uint8) and nodata (0) come from the VRT; the rest are GTiff creation options
                rio_shutil.copy(vrt, out, driver="GTiff", compress="deflate",
                                predictor=2, tiled=True, blockxsize=512, blockysize=512,
                                bigtiff="IF_SAFER", num_threads=threads)
        with rasterio.open(out, "r+") as dst:
            if dst.count == 4:
                dst.descriptions = ("R", "G", "B", "N")
                dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined]


def main():
    a = get_args()
    state = a.state.upper()
    p = pc.paths(a.root, state, a.year)
    if not os.path.exists(p["manifest"]):
        sys.exit(f"No manifest at {p['manifest']}; run step 1 first.")
    for d in (p["tiles"], p["native"], p["ledger"]):
        os.makedirs(d, exist_ok=True)
    ledger = os.path.join(p["ledger"], f"chunk_{a.chunk:05d}.csv")

    todo = pc.load_download_list(p["manifest"])
    rows = todo.iloc[a.chunk * a.chunk_size:(a.chunk + 1) * a.chunk_size]
    if rows.empty:
        print(f"Chunk {a.chunk}: no tiles (download list has {len(todo)}).", flush=True)
        return
    print(f"{state} {a.year} chunk {a.chunk}: {len(rows)} tiles -> {p['tiles']}", flush=True)

    n_ok = n_skip = n_fail = 0
    for k, r in enumerate(rows.itertuples(index=False), 1):
        sid, tid = r.system_index, r.tile_id
        final, part = pc.tile_path(p["tiles"], sid), pc.part_path(p["tiles"], sid)
        native = os.path.join(p["native"], f"{sid}.tif")
        tag = f"[{k}/{len(rows)}] {sid}"

        if os.path.exists(final):
            n_skip += 1
            pc.append_ledger(ledger, {"time": pc.now_utc(), "tile_id": tid, "system_index": sid,
                                      "status": "skipped_exists", "attempts": 0,
                                      "message": "validated file already present"})
            print(f"{tag} skip (exists)", flush=True)
            continue

        ok, info, attempt, nbytes, t_dl, t_rs = False, {"message": "not attempted"}, 0, "", "", ""
        for attempt in range(1, a.max_retries + 1):
            for f in (part, native):
                if os.path.exists(f):
                    os.remove(f)        # stale partial from this pipeline
            try:
                t0 = time.time()
                nbytes = download(r.href, native)
                t1 = time.time()
                resample(native, part, a.scale, a.resampling, a.threads)
                t2 = time.time()
                t_dl, t_rs = round(t1 - t0, 1), round(t2 - t1, 1)
                ok, info = pc.validate_tif(part, expected_scale=a.scale)
                if ok:
                    os.replace(part, final)
                    break
                msg, retryable = f"validation failed: {info['message']}", True
            except Exception as e:
                info = {"message": f"{type(e).__name__}: {e}"}
                msg = info["message"]
                retryable = any(t in msg.lower() for t in RETRYABLE)
            if attempt == a.max_retries or not retryable:
                break
            wait = min(300, int(10 * (1.8 ** attempt) + random.uniform(0, 10)))
            print(f"{tag} attempt {attempt} failed ({msg[:200]}); retry in {wait}s", flush=True)
            time.sleep(wait)

        for f in (native, part):
            if os.path.exists(f):
                os.remove(f)
        if ok:
            n_ok += 1
            print(f"{tag} ok ({info['bytes'] / 1e6:.0f} MB at {a.scale:g} m; native {nbytes / 1e6:.0f} MB, "
                  f"download {t_dl}s, resample {t_rs}s)", flush=True)
        else:
            n_fail += 1
            print(f"{tag} FAILED after {attempt} attempt(s): {info['message'][:300]}", flush=True)
        pc.append_ledger(ledger, {"time": pc.now_utc(), "tile_id": tid, "system_index": sid,
                                  "status": "validated" if ok else "failed", "attempts": attempt,
                                  "native_bytes": nbytes, "download_s": t_dl, "resample_s": t_rs,
                                  **{key: info.get(key, "") for key in
                                     ("bytes", "bands", "width", "height", "nodata_frac_max", "message")}})

    print(f"\nChunk {a.chunk} done: {n_ok} downloaded, {n_skip} already present, {n_fail} failed.", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
