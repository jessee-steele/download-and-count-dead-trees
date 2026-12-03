#!/usr/bin/env python3
"""
Step 5 (PC) - Ensemble tree detection on one chunk of validated 1 m tiles (one GPU task).

Chunk N = the same tiles as download chunk N (rows [N*chunk_size, (N+1)*chunk_size) of
the manifest's download list, sorted by system_index); tiles not downloaded yet are
logged as "not_downloaded" and skipped. For each tile:
  1. skipped if inference/points/<system_index>.gpkg already exists;
  2. every ensemble model predicts each 256 px window (32 px overlap) and the heatmaps
     are averaged (utils/inference.py:run_tiled_inference, copied unchanged from
     ~/us-tree-detection-geo-share into ../../inference/);
  3. peaks of the averaged heatmap above --peak_value (0.35) become points (EPSG of the
     tile) written to inference/_work_vect/<sid>.gpkg. Peaks are found once per min_distance
     in --min_distance (1, the primary setting) and --also_min_distance (2), on the same
     in-memory heatmap, and the file holds the union of the sets with one 0/1 column per
     setting ("md1", "md2"): the md<d> == 1 points are exactly what a single min_distance d
     run gives. Steps 6-8 count the points of one setting (default 1). With --also_min_distance ""
     only the primary setting is written, without flag columns (the original behaviour);
  4. the point file is checked (readable, same CRS as the tile) and moved to
     inference/points/<sid>.gpkg; the averaged heatmap is deleted (unless --keep_heatmap).
Every outcome is appended to inference/ledger/chunk_<N>.csv. Rerunning a chunk is safe.
Runs in the inference env ($INF_PYTHON, envs/tree_detection.requirements.txt). Model weights:
$MODELS_DIR/<model>/best.weights.h5 (default models/spe500/ beside this script), checked against
the SHA256SUMS file in that folder first.
"""

import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
INFERENCE_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "inference"))
DEFAULT_CONFIG = "config_ensemble_spe500"

# utils/inference.py and utils/segmentation.py import the module named by --config when
# they are imported, so it must be on sys.argv and sys.path before those imports.
if "--config" not in sys.argv:
    sys.argv += ["--config", DEFAULT_CONFIG]
sys.path.insert(0, INFERENCE_DIR)
sys.path.insert(0, HERE)
import pc_common as pc  # noqa: E402

LEDGER_FIELDS = ["time", "tile_id", "system_index", "status", "n_points", "infer_s", "total_s",
                 "heatmap_mb", "peak_value", "n_models", "host", "message"]


def get_args(cfg):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG, help="Config module in inference/")
    p.add_argument("--state", required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--chunk", type=int, required=True, help="Chunk number (SLURM_ARRAY_TASK_ID)")
    p.add_argument("--chunk_size", type=int, required=True)
    p.add_argument("--root", default=pc.DEFAULT_ROOT)
    p.add_argument("--limit", type=int, default=0, help="Only the first N tiles of the chunk (tests)")
    p.add_argument("--tiles", default="", help="Comma list of system_index to run instead of a chunk")
    p.add_argument("--tiles_dir", default="", help="Read tiles from here instead of <ST_YEAR>/tiles")
    p.add_argument("--models", default=",".join(cfg.ensemble_models),
                   help="Comma list of model folders to average (default: the 5 spe500 splits)")
    p.add_argument("--peak_value", type=float, default=cfg.peak_value)
    p.add_argument("--min_distance", type=int, default=cfg.min_distance)
    p.add_argument("--also_min_distance", default=",".join(str(d) for d in getattr(cfg, "also_min_distances", [])),
                   help='Extra min_distance settings flagged in the same point file ("" = none)')
    p.add_argument("--tile_size", type=int, default=256, help="Core window size (px)")
    p.add_argument("--overlap", type=int, default=32, help="Window overlap (px)")
    p.add_argument("--out_subdir", default="inference", help="Output folder inside <ST_YEAR>/")
    p.add_argument("--keep_heatmap", action="store_true", help="Keep the averaged heatmap rasters")
    return p.parse_args()


def append_ledger(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})
        f.flush()
        os.fsync(f.fileno())


def build_models(cfg, model_names, saved_dir, padded_size):
    """Same model construction as us-tree-detection-geo-share/scripts/inference.py."""
    from models import SFANet
    from utils.preprocess import preprocess_RGBN
    if cfg.model != "vgg" or cfg.bands != "RGBN" or cfg.geo_mode != "unit":
        raise ValueError("this step is written for VGG / RGBN / geo_mode 'unit' models")
    models, info = [], []
    for mn in model_names:
        w = os.path.join(saved_dir, mn, "best.weights.h5")
        if not os.path.exists(w):
            raise FileNotFoundError(f"Missing weights: {w}")
        train_model, inf_model = SFANet.build_model(
            (padded_size, padded_size, 4), preprocess_fn=preprocess_RGBN,
            geo_mode=cfg.geo_mode, geo_dim=3,
            film_hidden=cfg.geo_film_hidden, film_dropout=cfg.geo_film_dropout,
            backbone=cfg.backbone, encoder_weights=cfg.pretrain_w)
        train_model.load_weights(w)
        models.append(inf_model)
        st = os.stat(w)
        info.append({"model": mn, "weights": w, "bytes": st.st_size, "sha256": sha256_of(w),
                     "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))})
    return models, info


def sha256_of(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def check_weights(saved_dir, model_names):
    """Refuse to run if a weights file differs from the checksum recorded when it was copied."""
    sums_file = os.path.join(saved_dir, "SHA256SUMS")
    if not os.path.exists(sums_file):
        sys.exit(f"No SHA256SUMS in {saved_dir}; refusing to run with unverified weights.")
    sums = {}
    for line in open(sums_file):
        if line.strip():
            digest, rel = line.split(None, 1)
            sums[rel.strip().lstrip("*")] = digest
    for mn in model_names:
        rel = f"{mn}/best.weights.h5"
        if rel not in sums:
            sys.exit(f"{rel} is not listed in {sums_file}")
        got = sha256_of(os.path.join(saved_dir, rel))
        if got != sums[rel]:
            sys.exit(f"Checksum mismatch for {rel}: {got} != {sums[rel]} (weights changed since they were copied)")
    print(f"Weights verified against {sums_file}", flush=True)


def multi_md_postprocess(ui, method, distances):
    """Replacement for utils.inference._postprocess_confidence that finds peaks for several
    min_distance settings on the same float heatmap and writes their union with flags.

    Uses the original _tiled_peak_finding (256 px cores, 32 px overlap, as the original
    postprocess does), so each flagged set equals a single-setting run exactly.
    """
    import numpy as np
    import geopandas as gpd
    import rasterio

    def post(conf_map, transform, crs, output_path, min_distance, threshold_abs, threshold_rel):
        width = conf_map.shape[1]
        keys, vals, sets = [], [], {}
        for d in distances:
            idx, v = ui._tiled_peak_finding(conf_map=conf_map, input_size=256, overlap=32, min_distance=d,
                                            threshold_abs=threshold_abs, threshold_rel=threshold_rel,
                                            method=method)
            k = (idx[:, 0].astype(np.int64) * width + idx[:, 1]) if len(idx) else np.empty(0, np.int64)
            sets[d] = k
            keys.append(k)
            vals.append(np.asarray(v, dtype=np.float64).reshape(-1))
            print(f"Peaks min_distance {d}: {len(k)}", flush=True)
        allk, first = np.unique(np.concatenate(keys), return_index=True)
        conf = np.concatenate(vals)[first]
        rows, cols = allk // width, allk % width
        data = {"conf": conf}
        for d in distances:
            data[f"md{d}"] = np.isin(allk, sets[d]).astype(np.int8)
        if len(allk):
            x, y = rasterio.transform.xy(transform, rows, cols)
            gdf = gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(x, y), crs=crs)
        else:
            gdf = gpd.GeoDataFrame({c: [] for c in data}, geometry=[], crs=crs)
        vect_dir = os.path.dirname(output_path).replace("_raster", "_vect")
        os.makedirs(vect_dir, exist_ok=True)
        out = os.path.join(vect_dir, os.path.basename(os.path.splitext(output_path)[0]) + ".gpkg")
        gdf.to_file(out, driver="GPKG", mode="w")
        print(f"Saved {len(gdf)} points (union of min_distance {distances}) -> {out}", flush=True)
    return post


def check_points(gpkg, tile_tif):
    """Readable GeoPackage in the tile's CRS -> (ok, n_points, message)."""
    import pyogrio
    import rasterio
    try:
        meta = pyogrio.read_info(gpkg)
        with rasterio.open(tile_tif) as src:
            tile_crs = src.crs
        from pyproj import CRS
        if meta["crs"] is None or CRS.from_user_input(meta["crs"]) != CRS.from_user_input(tile_crs.to_wkt()):
            return False, 0, f"CRS mismatch: points {meta['crs']} vs tile {tile_crs}"
        return True, int(meta["features"]), ""
    except Exception as e:
        return False, 0, f"{type(e).__name__}: {e}"


def main():
    import importlib
    cfg_name = sys.argv[sys.argv.index("--config") + 1]
    cfg = importlib.import_module(cfg_name)
    a = get_args(cfg)
    state = a.state.upper()
    p = pc.paths(a.root, state, a.year)
    tiles_dir = a.tiles_dir or p["tiles"]
    out = os.path.join(p["base"], a.out_subdir)
    d_points, d_ledger = os.path.join(out, "points"), os.path.join(out, "ledger")
    d_wr, d_wv = os.path.join(out, "_work_raster"), os.path.join(out, "_work_vect")
    d_heat = os.path.join(out, "heatmaps")
    for d in (d_points, d_ledger, d_wr, d_wv):
        os.makedirs(d, exist_ok=True)
    tag_ledger = "tiles" if a.tiles else f"chunk_{a.chunk:05d}"
    ledger = os.path.join(d_ledger, f"{tag_ledger}.csv")

    todo = pc.load_download_list(p["manifest"])
    if a.tiles:
        want = [t.strip() for t in a.tiles.split(",") if t.strip()]
        rows = todo[todo["system_index"].isin(want)]
        missing = set(want) - set(rows["system_index"])
        if missing:
            sys.exit(f"Not in the {state} {a.year} download list: {sorted(missing)}")
    else:
        rows = todo.iloc[a.chunk * a.chunk_size:(a.chunk + 1) * a.chunk_size]
    if a.limit:
        rows = rows.head(a.limit)
    if rows.empty:
        print(f"Chunk {a.chunk}: no tiles.", flush=True)
        return

    model_names = [m.strip() for m in a.models.split(",") if m.strip()]
    print(f"{state} {a.year} {tag_ledger}: {len(rows)} tiles from {tiles_dir} -> {out}", flush=True)
    print(f"peak_value {a.peak_value}, min_distance {a.min_distance}, method {cfg.peak_method}, "
          f"windows {a.tile_size}+2x{a.overlap} px, {len(model_names)} model(s) averaged:", flush=True)
    for mn in model_names:
        print(f"  {mn}", flush=True)

    # Importing utils.inference sets mixed precision / XLA from the config, as in the original run
    import tensorflow as tf
    import utils.inference as ui
    from utils.inference import run_tiled_inference
    distances = [a.min_distance] + sorted({int(d) for d in a.also_min_distance.split(",") if d.strip()}
                                          - {a.min_distance})
    if len(distances) > 1:
        ui._postprocess_confidence = multi_md_postprocess(ui, getattr(cfg, "peak_method", "combine"), distances)
        print(f"Point files carry flags for min_distance {distances} (primary {a.min_distance})", flush=True)
    print(f"TensorFlow {tf.__version__}; GPUs: {[g.name for g in tf.config.list_physical_devices('GPU')]}", flush=True)
    if not tf.config.list_physical_devices("GPU"):
        sys.exit("No GPU visible; refusing to run inference on CPU.")

    check_weights(cfg.saved_model_directory, model_names)
    t0 = time.time()
    models, info = build_models(cfg, model_names, cfg.saved_model_directory, a.tile_size + 2 * a.overlap)
    print(f"Loaded {len(models)} model(s) in {time.time() - t0:.1f}s", flush=True)
    run_info = {"time": pc.now_utc(), "host": socket.gethostname(), "config": cfg_name,
                "peak_value": a.peak_value, "min_distance": a.min_distance, "min_distances_flagged": distances,
                "peak_method": cfg.peak_method,
                "tile_size": a.tile_size, "overlap": a.overlap, "models": info,
                "models_id": hashlib.sha1(",".join(model_names).encode()).hexdigest()[:10]}
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    host = socket.gethostname()
    n_ok = n_skip = n_fail = n_missing = 0
    for k, r in enumerate(rows.itertuples(index=False), 1):
        sid, tid = r.system_index, r.tile_id
        tif = os.path.join(tiles_dir, f"{sid}.tif")
        final = os.path.join(d_points, f"{sid}.gpkg")
        heat, work_gpkg = os.path.join(d_wr, f"{sid}.tif"), os.path.join(d_wv, f"{sid}.gpkg")
        tag = f"[{k}/{len(rows)}] {sid}"
        base_row = {"tile_id": tid, "system_index": sid, "peak_value": a.peak_value,
                    "n_models": len(models), "host": host}

        if os.path.exists(final):
            n_skip += 1
            append_ledger(ledger, {**base_row, "time": pc.now_utc(), "status": "skipped_exists"})
            print(f"{tag} skip (points exist)", flush=True)
            continue
        if not os.path.exists(tif):
            n_missing += 1
            append_ledger(ledger, {**base_row, "time": pc.now_utc(), "status": "not_downloaded"})
            print(f"{tag} not downloaded yet", flush=True)
            continue

        for f in (heat, work_gpkg):
            if os.path.exists(f):
                os.remove(f)
        t_start = time.time()
        ok, n_pts, msg, t_inf, heat_mb = False, 0, "", "", ""
        try:
            run_tiled_inference(models=models, input_path=tif, output_path=heat,
                                min_distance=a.min_distance, threshold_abs=a.peak_value,
                                threshold_rel=None, tile_size=a.tile_size, overlap=a.overlap)
            t_inf = round(time.time() - t_start, 1)
            if os.path.exists(heat):
                heat_mb = round(os.path.getsize(heat) / 1e6, 1)
            if not os.path.exists(work_gpkg):
                msg = "no point file written"
            else:
                ok, n_pts, msg = check_points(work_gpkg, tif)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"

        if ok:
            os.replace(work_gpkg, final)
            if a.keep_heatmap and os.path.exists(heat):
                os.makedirs(d_heat, exist_ok=True)
                os.replace(heat, os.path.join(d_heat, f"{sid}.tif"))
        for f in (heat, work_gpkg):
            if os.path.exists(f):
                os.remove(f)
        total = round(time.time() - t_start, 1)
        if ok:
            n_ok += 1
            print(f"{tag} ok: {n_pts} points, inference {t_inf}s, total {total}s, heatmap {heat_mb} MB (deleted"
                  f"{'' if not a.keep_heatmap else ' -> kept'})", flush=True)
        else:
            n_fail += 1
            print(f"{tag} FAILED: {msg[:300]}", flush=True)
        append_ledger(ledger, {**base_row, "time": pc.now_utc(), "status": "done" if ok else "failed",
                               "n_points": n_pts if ok else "", "infer_s": t_inf, "total_s": total,
                               "heatmap_mb": heat_mb, "message": msg[:500]})

    print(f"\n{tag_ledger} done: {n_ok} tiles with points, {n_skip} already done, "
          f"{n_missing} not downloaded yet, {n_fail} failed.", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
