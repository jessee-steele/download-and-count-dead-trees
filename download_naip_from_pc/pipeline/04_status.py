#!/usr/bin/env python3
"""
One-line status per state-year: everything under the pipeline root plus anything
listed in the targets file.

    ./submit.sh status [targets.csv]

Fast and read-only (reads manifests, ledgers, file names and squeue); fine on the
login node. For a full per-tile check use "./submit.sh verify ST YEAR".
"""

import argparse
import glob
import os
import re
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_common as nc  # noqa: E402

DEFAULT_TILE_GB = 0.182  # mean 1 m tile from the EE pipeline (CO 2021); used until a state-year has its own files


def read_targets(path):
    if not path or not os.path.exists(path):
        return []
    rows = []
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        m = re.match(r"^([A-Za-z]{2})\s*[,\s]\s*(\d{4})$", line)
        if m:
            rows.append((m.group(1).upper(), int(m.group(2))))
    return rows


def queue_by_target():
    """{'CO_2021': 'download running 4, pending 46'} from squeue job names pcnaip_<step>_<ST>_<YEAR>."""
    try:
        out = subprocess.run(["squeue", "--me", "-h", "-r", "-o", "%j|%T"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return {}
    counts = {}
    for line in out.splitlines():
        name, _, state = line.partition("|")
        m = re.match(r"^pcnaip_(manifest|download|verify|dispatch)_([A-Z]{2}_\d{4})$", name)
        if m:
            key = (m.group(2), m.group(1))
            counts.setdefault(key, {}).setdefault(state.lower(), 0)
            counts[key][state.lower()] += 1
    res = {}
    for (tag, step), c in counts.items():
        res.setdefault(tag, []).append(f"{step} " + ", ".join(f"{s} {n}" for s, n in sorted(c.items())))
    return {k: "; ".join(v) for k, v in res.items()}


def summarize(root, state, year):
    p = nc.paths(root, state, year)
    r = {"state_year": f"{state}_{year}", "manifest": os.path.exists(p["manifest"])}
    if not r["manifest"]:
        return r
    todo = nc.load_download_list(p["manifest"])
    want = set(todo["system_index"])
    on_disk = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(p["tiles"], "*.tif"))
               if not f.endswith(".part.tif")}
    done = want & on_disk
    failed = set()
    ledgers = glob.glob(os.path.join(p["ledger"], "chunk_*.csv"))
    if ledgers:
        led = pd.concat([pd.read_csv(f, dtype={"system_index": str}, usecols=["time", "system_index", "status"])
                         for f in ledgers], ignore_index=True)
        last = led.sort_values("time").groupby("system_index").tail(1)
        failed = set(last.loc[last["status"] == "failed", "system_index"]) - done
    gb = sum(os.path.getsize(nc.tile_path(p["tiles"], s)) for s in done) / 1e9
    tile_gb = gb / len(done) if done else DEFAULT_TILE_GB
    r.update(to_download=len(want), validated=len(done), failed=len(failed),
             pending=len(want) - len(done) - len(failed), gb_on_disk=gb,
             gb_projected=tile_gb * len(want))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=nc.DEFAULT_ROOT)
    ap.add_argument("--targets", default=None)
    a = ap.parse_args()

    found = set()
    for d in glob.glob(os.path.join(a.root, "[A-Z][A-Z]_[0-9][0-9][0-9][0-9]")):
        st, yr = os.path.basename(d).split("_")
        found.add((st, int(yr)))
    targets = read_targets(a.targets)
    keys = sorted(found | set(targets))
    if not keys:
        print(f"No state-years under {a.root} and no targets listed.")
        return

    queue = queue_by_target()
    rows = []
    for st, yr in keys:
        r = summarize(a.root, st, yr)
        r["in_targets"] = (st, yr) in targets
        r["jobs"] = queue.get(f"{st}_{yr}", "")
        if not r["manifest"]:
            r["stage"] = "manifest running" if "manifest" in r["jobs"] else "not started"
        elif r["validated"] == r["to_download"]:
            r["stage"] = "downloaded"
        elif r["jobs"]:
            r["stage"] = "downloading"
        elif r["failed"]:
            r["stage"] = "has failures"
        else:
            r["stage"] = "incomplete"
        rows.append(r)

    print(f"{'state-year':<11}{'target':<7}{'stage':<17}{'to get':>7}{'done':>7}{'failed':>7}"
          f"{'pending':>8}{'GB now':>8}{'GB full':>8}  jobs")
    for r in rows:
        if r["manifest"]:
            nums = (f"{r['to_download']:>7}{r['validated']:>7}{r['failed']:>7}{r['pending']:>8}"
                    f"{r['gb_on_disk']:>8.0f}{r['gb_projected']:>8.0f}")
        else:
            nums = f"{'-':>7}{'-':>7}{'-':>7}{'-':>8}{'-':>8}{'-':>8}"
        print(f"{r['state_year']:<11}{'yes' if r['in_targets'] else '':<7}{r['stage']:<17}{nums}  {r['jobs']}")

    have = sum(r.get("gb_on_disk", 0) for r in rows)
    full = sum(r.get("gb_projected", 0) for r in rows)
    print(f"\nTiles on scratch: {have / 1000:.2f} TB now, {full / 1000:.2f} TB when all listed state-years finish.")
    try:
        q = subprocess.run(["hdquota"], capture_output=True, text=True, timeout=30).stdout
        line = next((l for l in q.splitlines() if l.strip().startswith("Scratch")), "")
        if line:
            print("Scratch quota (size / used / available / use%): " + " ".join(line.split()[2:]))
    except Exception:
        pass


if __name__ == "__main__":
    main()
