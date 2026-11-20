import glob, sys, numpy as np
for sy in sys.argv[1:]:
    fs = glob.glob(f"/scratch/rxv7nr/naip_pc/{sy}/landsat_vi/tiles/*.npz")
    tot = {k: 0.0 for k in ["inside", "nirv_m_n", "nirv_s_n", "empty_m", "empty_s", "cells"]}
    for f in fs:
        z = np.load(f)
        tot["inside"] += z["inside"].sum(); tot["nirv_m_n"] += z["nirv_m_n"].sum(); tot["nirv_s_n"] += z["nirv_s_n"].sum()
        tot["cells"] += len(z["inside"]); tot["empty_m"] += (z["nirv_m_n"] == 0).sum(); tot["empty_s"] += (z["nirv_s_n"] == 0).sum()
    print(f"{sy}: {len(fs)} tiles; area without a value: matched {1 - tot['nirv_m_n'] / tot['inside']:.3%}, summer {1 - tot['nirv_s_n'] / tot['inside']:.3%}; "
          f"cell-parts with no value: matched {tot['empty_m'] / tot['cells']:.3%}, summer {tot['empty_s'] / tot['cells']:.3%}")
