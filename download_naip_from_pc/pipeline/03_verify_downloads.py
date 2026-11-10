#!/usr/bin/env python3
"""
Step 3 (PC) - Verify downloads for one state-year.

Combines the manifest, every ledger/chunk_*.csv and what is on disk into one
status per tile:
    validated  tiles/<system_index>.tif exists (and passes re-validation with --recheck)
    failed     latest ledger entry is a failure and no validated file exists
    missing    ledger says validated but the file is gone
    invalid    file exists but fails --recheck (left in place; reported only)
    pending    never attempted
Writes status.csv and failed_tiles.txt, prints a summary, and exits 1 unless
every tile is validated. Rerunning the download array retries only unfinished tiles.
"""

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_common as nc  # noqa: E402


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--root", default=nc.DEFAULT_ROOT)
    p.add_argument("--scale", type=float, default=1.0, help="Expected pixel size for --recheck")
    p.add_argument("--recheck", action="store_true", help="Re-open and re-validate every file on disk (slow)")
    return p.parse_args()


def main():
    a = get_args()
    state = a.state.upper()
    p = nc.paths(a.root, state, a.year)
    if not os.path.exists(p["manifest"]):
        sys.exit(f"No manifest at {p['manifest']}")

    todo = nc.load_download_list(p["manifest"])[["tile_id", "system_index", "acq_date", "forest_px"]]

    ledgers = sorted(glob.glob(os.path.join(p["ledger"], "chunk_*.csv")))
    if ledgers:
        led = pd.concat([pd.read_csv(f, dtype={"system_index": str}) for f in ledgers], ignore_index=True)
        led = led.sort_values("time").groupby("system_index").tail(1)
        led = led[["system_index", "status", "attempts", "time", "message"]].rename(
            columns={"status": "ledger_status", "time": "ledger_time", "message": "ledger_message"})
        st = todo.merge(led, on="system_index", how="left")
    else:
        st = todo.assign(ledger_status=pd.NA, attempts=pd.NA, ledger_time=pd.NA, ledger_message=pd.NA)

    st["on_disk"] = st["system_index"].map(lambda s: os.path.exists(nc.tile_path(p["tiles"], s)))

    def classify(r):
        if r.on_disk:
            return "validated"
        if r.ledger_status in ("validated", "skipped_exists"):
            return "missing"
        if r.ledger_status == "failed":
            return "failed"
        return "pending"

    st["status"] = st.apply(classify, axis=1)
    st.loc[st["status"] == "missing", "ledger_message"] = "ledger says downloaded but file is not on disk"

    if a.recheck:
        for i in st.index[st["on_disk"]]:
            ok, info = nc.validate_tif(nc.tile_path(p["tiles"], st.at[i, "system_index"]), a.scale)
            if not ok:
                st.at[i, "status"] = "invalid"
                st.at[i, "ledger_message"] = f"recheck: {info['message']}"

    tmp = p["status"] + ".tmp"
    st.to_csv(tmp, index=False)
    os.replace(tmp, p["status"])
    bad = st[st["status"] != "validated"]
    with open(p["failed"], "w") as f:
        for r in bad.itertuples():
            f.write(f"{r.system_index}\t{r.status}\t{'' if pd.isna(r.ledger_message) else r.ledger_message}\n")

    # Files on disk the manifest doesn't expect, and leftover partials.
    expected = set(st["system_index"])
    on_disk = glob.glob(os.path.join(p["tiles"], "*.tif"))
    parts = [f for f in on_disk if f.endswith(".part.tif")]
    extra = [f for f in on_disk if not f.endswith(".part.tif")
             and os.path.basename(f)[:-4] not in expected]

    counts = st["status"].value_counts()
    total_gb = sum(os.path.getsize(nc.tile_path(p["tiles"], s))
                   for s in st.loc[st["on_disk"], "system_index"]) / 1e9
    print(f"{state} {a.year}: {len(st)} tiles in download list ({total_gb:.1f} GB on disk)")
    for k in ("validated", "failed", "invalid", "missing", "pending"):
        print(f"  {k:<10}{int(counts.get(k, 0)):>7}")
    if parts:
        print(f"  {len(parts)} leftover .part.tif files (a job may still be running or was killed)")
    if extra:
        print(f"  {len(extra)} .tif files not in the manifest's download list")
    if not bad.empty:
        print("\nMost common problems:")
        print(bad["ledger_message"].fillna("(never attempted)").str[:120].value_counts().head(5).to_string())
    print(f"\nStatus: {p['status']}\nNot validated: {p['failed']}")
    sys.exit(0 if bad.empty else 1)


if __name__ == "__main__":
    main()
