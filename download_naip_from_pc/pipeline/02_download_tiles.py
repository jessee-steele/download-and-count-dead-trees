#!/usr/bin/env python3
"""
Step 2 (PC) - Download one chunk of a state-year manifest (one SLURM array task).

Chunk N = rows [N*chunk_size, (N+1)*chunk_size) of the manifest's download list,
sorted by system_index. Each tile is:
  1. skipped if tiles/<system_index>.tif already exists (only validated files get that name);
  2. downloaded at native resolution from Planetary Computer (signed URL, parallel
     byte ranges) to tiles/_native/;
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
    p.add_argument("--resampling", default="ee_bilinear",
                   choices=["ee_bilinear", "nearest", "bilinear", "cubic", "average"],
                   help="ee_bilinear = point-sampled bilinear matching Earth Engine (default)")
    p.add_argument("--max_retries", type=int, default=6)
    p.add_argument("--threads", type=int, default=4, help="GDAL threads for resampling")
    p.add_argument("--connections", type=int, default=8, help="Parallel HTTP range requests per tile")
    return p.parse_args()


MIN_RANGE_MBPS = 2.0     # a range slower than this after GRACE_S is abandoned and re-requested
GRACE_S = 4.0


class SlowRange(Exception):
    pass


def _fetch_range(url, fd, start, end, tries=8):
    """GET bytes [start, end] on a fresh connection and write them at their offset in fd.

    Connections to PC storage are bimodal (~10 MB/s or stuck near ~1 MB/s; measured
    2026-11-10), so a range that is crawling after GRACE_S seconds is dropped and
    re-requested on a new connection, which is usually a fast one.
    Returns (bytes written, number of slow restarts).
    """
    import requests
    restarts = 0
    for attempt in range(1, tries + 1):
        try:
            # no Session: every attempt opens its own connection, so a slow one is never reused
            with requests.get(url, headers={"Range": f"bytes={start}-{end}", "Connection": "close"},
                              stream=True, timeout=(30, 60)) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"HTTP {r.status_code} for range {start}-{end}")
                pos, t0 = start, time.time()
                for block in r.iter_content(chunk_size=1 << 20):
                    os.pwrite(fd, block, pos)
                    pos += len(block)
                    dt = time.time() - t0
                    if dt > GRACE_S and (pos - start) / 1e6 / dt < MIN_RANGE_MBPS and attempt < tries:
                        raise SlowRange()
            if pos != end + 1:
                raise RuntimeError(f"short range {start}-{end}: got {pos - start} bytes")
            return pos - start, restarts
        except SlowRange:
            restarts += 1                 # retry immediately on a new connection
        except Exception:
            if attempt == tries:
                raise
            time.sleep(3 * attempt + random.uniform(0, 3))
    raise RuntimeError(f"range {start}-{end} failed after {tries} attempts")


def download(href, dest, connections=8, part_mb=16):
    """Download a signed blob to dest as parallel byte ranges; verify the total size.

    One connection to Planetary Computer's storage runs at either ~10 MB/s or ~1 MB/s,
    unpredictably (measured from Rivanna 2026-11-10; the SAS token makes no difference).
    So each tile is split into part_mb ranges taken from a shared queue by `connections`
    workers, each range on a fresh connection, and crawling ranges are re-requested.
    Returns (bytes written, slow-range restarts).
    """
    from concurrent.futures import ThreadPoolExecutor
    import planetary_computer
    import requests
    url = planetary_computer.sign_url(href)          # caches SAS tokens and renews them when they expire
    h = requests.head(url, timeout=(30, 60))
    if h.status_code != 200:
        raise RuntimeError(f"HTTP {h.status_code} for {href.rsplit('/', 1)[-1]}")
    size = int(h.headers.get("Content-Length", 0))
    if size <= 0:
        raise RuntimeError("no Content-Length from storage")
    part = max(1, int(part_mb * 1024 * 1024))
    ranges = [(s, min(s + part, size) - 1) for s in range(0, size, part)]
    tmp = dest + ".dl"
    fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        os.ftruncate(fd, size)
        with ThreadPoolExecutor(max_workers=connections) as pool:
            results = list(pool.map(lambda r: _fetch_range(url, fd, *r), ranges))
    finally:
        os.close(fd)
    got = sum(b for b, _ in results)
    restarts = sum(s for _, s in results)
    if got != size or os.path.getsize(tmp) != size:
        os.remove(tmp)
        raise RuntimeError(f"incomplete download: {got} of {size} bytes")
    os.replace(tmp, dest)
    return size, restarts


PROFILE = dict(driver="GTiff", compress="deflate", predictor=2, tiled=True,
               blockxsize=512, blockysize=512, bigtiff="IF_SAFER")


def resample_point_bilinear(native, out, scale, block_rows=512):
    """Bilinear interpolation of the native image AT each output pixel centre (4 nearest
    native pixels), like Earth Engine's resample('bilinear').

    Why not GDAL's bilinear: when downsampling (0.6 m -> 1 m) GDAL widens the bilinear
    kernel to the output pixel size, which smooths the image. Measured 2026-11-10 on
    m_3610301_ne_13_060_20210708: GDAL-resampled PC tile R-band sharpness 19.4 vs 28.7 for
    the EE download, and 15% fewer detections from the split1 model (extra EE points were
    near-threshold). The training patches were Earth Engine exports, so the pipeline
    matches Earth Engine. Output pixels touching NoData (all bands 0) are NoData.
    Same CRS; output grid anchored at the image's top-left corner.
    """
    import numpy as np
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.transform import from_origin
    from rasterio.windows import Window
    with rasterio.open(native) as src:
        left, bottom, right, top = src.bounds
        rx, ry = src.res
        width = int(round((right - left) / scale))
        height = int(round((top - bottom) / scale))
        nb = src.count
        # output pixel centres in native pixel coordinates (native pixel centres at k + 0.5)
        fx = (np.arange(width) + 0.5) * scale / rx - 0.5
        x0 = np.clip(np.floor(fx).astype(np.int64), 0, src.width - 1)
        x1 = np.clip(x0 + 1, 0, src.width - 1)
        wx = np.clip(fx - x0, 0, 1).astype(np.float32)
        fy_all = (np.arange(height) + 0.5) * scale / ry - 0.5
        prof = dict(PROFILE, width=width, height=height, count=nb, dtype="uint8", nodata=0,
                    crs=src.crs, transform=from_origin(left, top, scale, scale))
        if nb == 4:   # RGB + NIR: mark the 4th band as a plain extra band, not alpha
            prof.update(photometric="RGB", alpha="UNSPECIFIED")
        with rasterio.open(out, "w", **prof) as dst:
            for r0 in range(0, height, block_rows):
                fy = fy_all[r0:r0 + block_rows]
                y0 = np.clip(np.floor(fy).astype(np.int64), 0, src.height - 1)
                y1 = np.clip(y0 + 1, 0, src.height - 1)
                wy = np.clip(fy - y0, 0, 1).astype(np.float32)[:, None]
                ra, rb = int(y0.min()), int(y1.max())
                a = src.read(window=Window(0, ra, src.width, rb - ra + 1))      # (bands, rows, cols)
                y0l, y1l = y0 - ra, y1 - ra
                nod = (a == 0).all(0)
                bad = nod[y0l][:, x0] | nod[y0l][:, x1] | nod[y1l][:, x0] | nod[y1l][:, x1]
                o = np.empty((nb, len(fy), width), dtype=np.uint8)
                for b in range(nb):
                    top_r = a[b][y0l].astype(np.float32)
                    bot_r = a[b][y1l].astype(np.float32)
                    t = top_r[:, x0] * (1 - wx) + top_r[:, x1] * wx
                    u = bot_r[:, x0] * (1 - wx) + bot_r[:, x1] * wx
                    v = np.rint(t * (1 - wy) + u * wy)
                    v[bad] = 0
                    o[b] = np.clip(v, 0, 255).astype(np.uint8)
                dst.write(o, window=Window(0, r0, width, len(fy)))
            if nb == 4:
                dst.descriptions = ("R", "G", "B", "N")
                dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined]


def resample(native, out, scale, resampling, threads):
    """Resample native -> scale m in the image's own CRS, streaming block by block.

    resampling "ee_bilinear" (the pipeline default) = resample_point_bilinear above;
    other values use GDAL's warper (bilinear here smooths when downsampling).
    """
    if resampling == "ee_bilinear":
        return resample_point_bilinear(native, out, scale)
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

        ok, info, attempt, nbytes, t_dl, t_rs, restarts = False, {"message": "not attempted"}, 0, "", "", "", 0
        for attempt in range(1, a.max_retries + 1):
            for f in (part, native):
                if os.path.exists(f):
                    os.remove(f)        # stale partial from this pipeline
            try:
                t0 = time.time()
                nbytes, restarts = download(r.href, native, connections=a.connections)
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
                  f"download {t_dl}s = {nbytes / 1e6 / max(t_dl, 0.1):.1f} MB/s, {restarts} slow-range restarts, "
                  f"resample {t_rs}s)", flush=True)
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
