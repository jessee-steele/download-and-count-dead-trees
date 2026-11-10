#!/usr/bin/env python3
"""
Step 2 - Download one chunk of a state-year manifest (one SLURM array task).

Chunk N = rows [N*chunk_size, (N+1)*chunk_size) of the manifest's download list,
sorted by system_index. Each tile is:
  1. skipped if tiles/<system_index>.tif already exists (only validated files get that name);
  2. downloaded to tiles/<system_index>.part.tif at --scale m;
  3. validated (readable, 3-4 uint8 bands, expected pixel size, consistent NoData);
  4. renamed to tiles/<system_index>.tif.
Every outcome is appended to ledger/chunk_<N>.csv. Rerunning a chunk is safe.
"""

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import naip_common as nc  # noqa: E402

RETRYABLE = ("429", "too many requests", "rate", "quota", "timed out", "timeout",
             "connection", "temporarily unavailable", "internal error", "503", "502", "500")


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--chunk", type=int, required=True, help="Chunk number (SLURM_ARRAY_TASK_ID)")
    p.add_argument("--chunk_size", type=int, required=True)
    p.add_argument("--root", default=nc.DEFAULT_ROOT)
    p.add_argument("--key_path", default=nc.DEFAULT_KEY_PATH)
    p.add_argument("--scale", type=float, default=1.0, help="Output pixel size in metres")
    p.add_argument("--resampling", default="bilinear", choices=["near", "bilinear", "bicubic", "average"])
    p.add_argument("--max_retries", type=int, default=6)
    # geedim splits a 1 m NAIP tile into ~120 pieces and by default fetches 32 at once,
    # so a few images in parallel exceed the project's 40-concurrent-request limit.
    # Never leave it uncapped: fall back to 9 (= 36 budget / 4 tasks) if not given.
    p.add_argument("--max_requests", type=int, default=9,
                   help="Max concurrent Earth Engine requests for this task. submit.sh sets it to "
                        "EE_MAX_REQUESTS / MAX_CONCURRENT so all tasks together stay under the project limit.")
    p.add_argument("--threads", type=int, default=None, help=argparse.SUPPRESS)  # deprecated no-op; kept so older job scripts still run
    return p.parse_args()


def main():
    a = get_args()
    state = a.state.upper()
    p = nc.paths(a.root, state, a.year)
    if not os.path.exists(p["manifest"]):
        sys.exit(f"No manifest at {p['manifest']}; run step 1 first.")
    os.makedirs(p["tiles"], exist_ok=True)
    os.makedirs(p["ledger"], exist_ok=True)
    ledger = os.path.join(p["ledger"], f"chunk_{a.chunk:05d}.csv")

    todo = nc.load_download_list(p["manifest"])
    rows = todo.iloc[a.chunk * a.chunk_size:(a.chunk + 1) * a.chunk_size]
    if rows.empty:
        print(f"Chunk {a.chunk}: no tiles (download list has {len(todo)}).", flush=True)
        return
    print(f"{state} {a.year} chunk {a.chunk}: {len(rows)} tiles -> {p['tiles']}", flush=True)

    ee = None
    n_ok = n_skip = n_fail = 0
    for k, r in enumerate(rows.itertuples(index=False), 1):
        sid, tid = r.system_index, r.tile_id
        final, part = nc.tile_path(p["tiles"], sid), nc.part_path(p["tiles"], sid)
        tag = f"[{k}/{len(rows)}] {sid}"

        if os.path.exists(final):
            n_skip += 1
            nc.append_ledger(ledger, {"time": nc.now_utc(), "tile_id": tid, "system_index": sid,
                                      "status": "skipped_exists", "attempts": 0,
                                      "message": "validated file already present"})
            print(f"{tag} skip (exists)", flush=True)
            continue

        if ee is None:
            ee = nc.init_ee(a.key_path)
            import geemap
        image = ee.ImageCollection(nc.NAIP_COLLECTION).filter(ee.Filter.eq("system:index", sid)).first()

        ok, info, attempt = False, {"message": "not attempted"}, 0
        for attempt in range(1, a.max_retries + 1):
            if os.path.exists(part):
                os.remove(part)  # stale partial from this pipeline
            try:
                extra = {"max_requests": a.max_requests} if a.max_requests else {}
                geemap.download_ee_image(image, filename=part, region=image.geometry(), scale=a.scale,
                                         resampling=a.resampling, dtype="uint8", overwrite=True, **extra)
                if not os.path.exists(part):
                    raise RuntimeError("download returned without writing a file")
                ok, info = nc.validate_tif(part, expected_scale=a.scale)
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
            wait = min(300, int(15 * (1.8 ** attempt) + random.uniform(0, 15)))
            print(f"{tag} attempt {attempt} failed ({msg[:200]}); retry in {wait}s", flush=True)
            time.sleep(wait)

        if ok:
            n_ok += 1
            print(f"{tag} ok ({info['bytes'] / 1e6:.0f} MB, {info['bands']} bands)", flush=True)
        else:
            n_fail += 1
            if os.path.exists(part):
                os.remove(part)
            print(f"{tag} FAILED after {attempt} attempt(s): {info['message'][:300]}", flush=True)
        nc.append_ledger(ledger, {"time": nc.now_utc(), "tile_id": tid, "system_index": sid,
                                  "status": "validated" if ok else "failed", "attempts": attempt,
                                  **{key: info.get(key, "") for key in
                                     ("bytes", "bands", "width", "height", "nodata_frac_max", "message")}})

    print(f"\nChunk {a.chunk} done: {n_ok} downloaded, {n_skip} already present, {n_fail} failed.", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
