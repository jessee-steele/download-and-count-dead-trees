#!/usr/bin/env python3
"""
One-off: dead-tree counts per NAIP year on the Oregon common hectares (or_timeseries_stack.py:
the same 14.3 M water-masked hectares imaged in 2012, 2014, 2016, 2020 and 2022), for simple
time-series line charts (or_timeseries_counts.R).

Writes /scratch/rxv7nr/naip_pc/_analysis/or_timeseries/or_timeseries_counts.csv, one row per
population x year:
  population  "all hectares" or "hectares with >= 1 dead tree" (that year)
  year, hectares, total (dead trees), mean, median, p10, p25, p75, p90 (dead trees per hectare)
Run through sbatch (reads the 47-band stack).
"""
import os

import numpy as np
import pandas as pd

D = "/scratch/rxv7nr/naip_pc/_analysis/or_timeseries"
STACK = os.path.join(D, "or_stack_2012_2014_2016_2020_2022.tif")
YEARS = [2012, 2014, 2016, 2020, 2022]


def main():
    import rasterio
    s = rasterio.open(STACK)
    d = list(s.descriptions)
    n = {y: s.read(d.index(f"n_trees_{y}") + 1) for y in YEARS}
    ok = np.all([np.isfinite(n[y]) for y in YEARS], axis=0)
    rows = []
    for y in YEARS:
        x = n[y][ok].astype(np.float64)
        for pop, v in (("all hectares", x), ("hectares with >= 1 dead tree", x[x >= 1])):
            p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
            rows.append(dict(population=pop, year=y, hectares=v.size, total=v.sum(), mean=v.mean(), median=p50,
                             p10=p10, p25=p25, p75=p75, p90=p90))
    df = pd.DataFrame(rows)
    out = os.path.join(D, "or_timeseries_counts.csv")
    df.to_csv(out, index=False, float_format="%.6g")
    print(df.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
