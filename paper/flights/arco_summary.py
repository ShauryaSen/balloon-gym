"""loon1 cross-check summary: arco_check.py outputs -> arco.json (95 % bootstrap over flights)

    python arco_summary.py ARCO_DIR OUT.json
"""

import glob
import json
import os
import sys

import numpy as np

from summarize import boot_weights, error_stats, sha


def main(arco_dir, out):
    paths = sorted(glob.glob(os.path.join(arco_dir, "arco-*.npz")))
    D = [dict(np.load(p)) for p in paths]
    cat = lambda k: np.concatenate([d[k] for d in D])
    f = cat("s_flight").astype(int)
    _, fid = np.unique(f, return_inverse=True)
    W = boot_weights(fid.max() + 1)
    loon = np.stack([cat("s_u"), cat("s_v")], 1)
    pool = np.stack([cat("s_era_u"), cat("s_era_v")], 1)
    arco = np.stack([cat("arco_u"), cat("arco_v")], 1)
    starts = {}
    res = {"inputs": {os.path.basename(p): sha(p) for p in paths},
           "windows": [str(np.datetime64(int(d["s_t"].min()), "s").astype("datetime64[D]")) + " ff." for d in D],
           "pool_minus_loon": error_stats(fid, pool - loon, W), "arco_minus_loon": error_stats(fid, arco - loon, W),
           "pool_minus_arco": error_stats(fid, pool - arco, W)}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: (v["rms_per_component"] if isinstance(v, dict) and "rms_per_component" in v else v)
                      for k, v in res.items() if k != "inputs"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
