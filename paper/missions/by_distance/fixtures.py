"""SYNTHETIC score rows for tests and for trying the figure. Not results: the hit probabilities below are made up."""

from __future__ import annotations

import numpy as np

import distance_geometry as G


def synthetic_rows(geo: dict, p_ble=(0.5, 0.15, 0.10, 0.05), p_cal=(0.5, 0.15, 0.10, 0.05), p_drift=None, p_steer=None,
                   seeds=(1, 2, 3, 4, 5), seed=0, jitter=0.0):
    """Rows in load_rows' schema. Slot (launch, site, window) is seen with the arm's probability for its band."""
    rng = np.random.default_rng(seed)
    band = G.slot_band(geo)
    L = len(geo["seeds"])

    def flights(p, n):
        p = np.asarray(p, float)[band]
        return rng.random((n, *band.shape)) < np.clip(p + jitter * rng.standard_normal((n, 1, 1, 1)), 0, 1)

    rows = []
    for arm, p in (("ble", p_ble), ("cbottle_calibrated", p_cal)):
        h = flights(p, len(seeds))
        for k, tseed in enumerate(seeds):
            rows += [{"arm": arm, "train_seed": tseed, "launch_seed": int(geo["seeds"][i]), "hits": h[k, i].astype(int).tolist(),
                      "visits": int(h[k, i].sum())} for i in range(L)]
    for arm, p in (("drift", p_drift), ("steer", p_steer)):
        if p is not None:
            h = flights(p, 1)[0]
            rows += [{"arm": arm, "launch_seed": int(geo["seeds"][i]), "hits": h[i].astype(int).tolist()} for i in range(L)]
    return rows
