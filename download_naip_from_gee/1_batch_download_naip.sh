#!/bin/bash

OUT_DIR="/scratch/rxv7nr/NAIP_0.6m" #just changed the NetID and 1m to 0.6m

python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon1" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon2" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon3" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon4" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon5" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon6" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon7" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon8" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon9" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon10" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon11" --scale 0.6 --out_dir "$OUT_DIR" &
python3 -u 0_download_naip.py --state CO --year 2021 --roi "co_polygon12" --scale 0.6 --out_dir "$OUT_DIR"

wait  # Wait for all background jobs to finish
