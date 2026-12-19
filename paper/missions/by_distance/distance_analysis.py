"""Offline analysis of targeted observation by distance (targetdistance1; plan in paper/EXPERIMENTS.md, Dec 17).

Input: which (site, open window) slots each flight observed, per controller and launch. Everything else (each site's
distance band) comes from the launch geometry (distance_geometry.py), so no wind or score is recomputed here.

Unit: a slot = one site in one open window (8 sites x 4 windows x 384 launches = 12,288 slots). A slot counts once if
any balloon was within 50 km while it was open (mission_scores.slot_hits). Rate in a band = slots seen / slots in it.

Comparison, in percentage points, per training seed k (calibrated seed k paired with BLE seed k):
    gap_b(k)  = rate_calibrated(k, band b) - rate_BLE(k, band b)
    primary   = gap_far - gap_near          (mean over seeds)
    far gap   = gap_far                     (the claim needs this, positive and supported by its interval)
Intervals: 95% percentile bootstrap, 10,000 draws, seed 0. Each draw resamples the twelve test months with
replacement and the five seed pairs with replacement, together; a flight is never split (its 8 x 4 slots move with
its launch). Rates in a draw are pooled over the resampled months' slots.

Nothing here selects anything from scores. Thresholds are not tuned: the sparse-hit flag below only labels cells.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import distance_geometry as G

LEARNED = ("ble", "cbottle_calibrated")  # BLE first: gaps are calibrated minus BLE
REFERENCES = ("drift", "steer")
N_BOOT = 10_000
BOOT_SEED = 0
SPARSE_HITS = 10  # flag any (arm, seed, band) cell with fewer slots seen than this; a label, not a rule
EDGE_SHIFT_KM = 10.0
NEAR, FAR = 1, 3


# --------------------------------------------------------------------------------------------------- input


class Scores:
    """hits[arm]: bool (seeds, launches, sites, windows) for LEARNED arms, (launches, sites, windows) for references"""

    def __init__(self, hits: dict[str, np.ndarray], source: str = ""):
        self.hits, self.source = hits, source

    @property
    def n_seeds(self) -> int:
        return self.hits["ble"].shape[0]


def load_rows(rows, geo: dict, source: str = "") -> Scores:
    """Rows -> Scores. `rows` is a JSONL path or an iterable of dicts. A row is one flight:
        arm          "ble" | "cbottle_calibrated" (learned) | "drift" | "steer" (references)
        train_seed   the training seed (learned arms; paired by value across the two arms; omit for references)
        launch_seed  0..383, the test launch (fleet3 / matched2 manifest seeds)
        hits         8 x 4 list of 0/1: slot_hits(...) of the flown track, sites x windows
    and optionally `visits` (checked against hits). Anything else is ignored. Missing, duplicate or misshaped rows are an error."""
    if isinstance(rows, (str, Path)):
        rows = [json.loads(line) for line in Path(rows).read_text().splitlines() if line.strip()]
    seeds = list(map(int, geo["seeds"]))
    where = {s: i for i, s in enumerate(seeds)}
    shape = geo["windows"].shape[:3]
    cells: dict[tuple, np.ndarray] = {}
    for r in rows:
        if "site" in r:
            if r["split"] != "test2022":
                raise ValueError("expected test2022 site rows only")
            arm = r["source"] or r["controller"]
            if arm == "archive":
                continue
            r = dict(r, arm=arm, train_seed=r["seed"])
        arm = r["arm"]
        if arm not in (*LEARNED, *REFERENCES):
            raise ValueError(f"unknown arm {arm!r}")
        key = (arm, int(r["train_seed"]) if arm in LEARNED else None)
        if (arm in LEARNED) != (r.get("train_seed") is not None):
            raise ValueError(f"{arm}: train_seed is for learned arms only")
        if key not in cells:
            cells[key] = np.full(shape, -1, np.int8)
        i = where.get(int(r["launch_seed"]))
        if i is None:
            raise ValueError(f"launch_seed {r['launch_seed']} is not a test launch")
        if "site" in r:
            j = int(r["site"])
            if not 0 <= j < shape[1] or cells[key][i, j, 0] != -1:
                raise ValueError("duplicate or invalid site")
            if not np.isclose(r["nearest_start_km"], geo["distance_km"][i,j], atol=0.01) or not np.allclose(
                    r["windows_hours"], geo["windows"][i,j], atol=1e-4):
                raise ValueError("site distance or windows disagree with launch")
            h = np.asarray(r["hits"])
            if h.shape != (shape[2],) or not np.isin(h, (0,1)).all() or h.sum() != r["site_hits"]:
                raise ValueError("invalid site hits")
            cells[key][i,j] = h
            continue
        h = np.asarray(r["hits"], int)
        if h.shape != shape[1:] or not np.isin(h, (0, 1)).all():
            raise ValueError(f"{key} launch {r['launch_seed']}: hits must be {shape[1:]} of 0/1")
        if "visits" in r and int(r["visits"]) != int(h.sum()):
            raise ValueError(f"{key} launch {r['launch_seed']}: visits {r['visits']} != hits.sum() {int(h.sum())}")
        if cells[key][i, 0, 0] != -1:
            raise ValueError(f"{key}: launch {r['launch_seed']} appears twice")
        cells[key][i] = h
    for key, a in cells.items():
        if (a == -1).any():
            raise ValueError(f"{key}: {int((a == -1).any(axis=(1,2)).sum())} of {len(seeds)} launches missing")
    train = {arm: sorted(k[1] for k in cells if k[0] == arm) for arm in LEARNED}
    if train["ble"] != train["cbottle_calibrated"] or not train["ble"]:
        raise ValueError(f"BLE and calibrated need the same training seeds, got {train}")
    hits = {arm: np.stack([cells[(arm, k)] for k in train[arm]]).astype(bool) for arm in LEARNED}
    for arm in REFERENCES:
        if (arm, None) in cells:
            hits[arm] = cells[(arm, None)].astype(bool)
    return Scores(hits, source)


# --------------------------------------------------------------------------------------------------- counts


def month_band_tables(hits: np.ndarray, band: np.ndarray, month: np.ndarray, mask: np.ndarray | None = None):
    """Slots seen per (leading..., month, band) and slots per (month, band). hits (..., L, sites, windows); band, mask (L, sites, windows)"""
    months = np.unique(month)
    keep = np.ones_like(band, bool) if mask is None else mask
    den = np.zeros((len(months), 4), np.int64)
    num = np.zeros(hits.shape[:-3] + (len(months), 4), np.int64)
    for j, m in enumerate(months):
        sel = (month == m)[:, None, None] & keep
        for b in range(4):
            cell = sel & (band == b)
            den[j, b] = cell.sum()
            num[..., j, b] = (hits & cell).sum(axis=(-3, -2, -1))
    return num, den


def rates(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)


# --------------------------------------------------------------------------------------------------- bootstrap


def statistics_from(num_c: np.ndarray, num_b: np.ndarray, den: np.ndarray) -> dict[str, np.ndarray]:
    """num_*: (..., seeds, 4) slots seen, den (..., 4). Gap per seed and band in pp, and the mean-over-seeds statistics"""
    gap = 100.0 * (rates(num_c, den[..., None, :]) - rates(num_b, den[..., None, :]))
    g = gap.mean(axis=-2)  # over seeds
    return {"seed_gap": gap, "gap": g, "primary": g[..., FAR] - g[..., NEAR], "far_gap": g[..., FAR], "near_gap": g[..., NEAR]}


def draws(n_boot: int, n_seeds: int, n_months: int, seed: int = BOOT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """(month multiplicities (R, months), seed indices (R, seeds)): the months and the seed pairs are resampled together"""
    rng = np.random.default_rng(seed)
    month_w = np.stack([np.bincount(rng.integers(0, n_months, n_months), minlength=n_months) for _ in range(n_boot)])
    return month_w, rng.integers(0, n_seeds, (n_boot, n_seeds))


def bootstrap(num_c: np.ndarray, num_b: np.ndarray, den: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED, resample=None) -> dict[str, np.ndarray]:
    """Resample months and seed pairs together. num_*: (seeds, months, 4); den: (months, 4). Returns arrays over draws"""
    S, M, _ = num_c.shape
    month_w, seed_idx = resample if resample is not None else draws(n_boot, S, M, seed)
    pooled_c = np.einsum("rm,smb->rsb", month_w, num_c)  # (R, S, 4): slots seen, pooled over the resampled months
    pooled_b = np.einsum("rm,smb->rsb", month_w, num_b)
    take = np.arange(len(month_w))[:, None]
    return statistics_from(pooled_c[take, seed_idx], pooled_b[take, seed_idx], month_w @ den)


def interval(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def compare(scores: Scores, geo: dict, mask: np.ndarray | None = None, edges=G.EDGES_KM, n_boot: int = N_BOOT) -> dict:
    """Everything for one slot subset and one set of band edges"""
    band = G.slot_band(geo, edges)
    num_c, den = month_band_tables(scores.hits["cbottle_calibrated"], band, geo["month"], mask)
    num_b, _ = month_band_tables(scores.hits["ble"], band, geo["month"], mask)
    point = statistics_from(num_c.sum(-2), num_b.sum(-2), den.sum(0))
    boot = bootstrap(num_c, num_b, den, n_boot)
    out = {"slots": den.sum(0).tolist(), "seeds": int(scores.n_seeds), "seeds_gap_pp": point["seed_gap"].tolist(),
           "gap_pp": {}, "boot_draws_with_empty_band": int((~np.isfinite(boot["gap"])).any(axis=-1).sum())}
    for b, name in enumerate(G.SHORT):
        out["gap_pp"][name] = {"mean": float(point["gap"][b]), "ci95": interval(boot["gap"][:, b])}
    seed_pp = {"primary": point["seed_gap"][..., FAR] - point["seed_gap"][..., NEAR], "far_gap": point["seed_gap"][..., FAR],
               "near_gap": point["seed_gap"][..., NEAR]}
    for name, seeds_pp in seed_pp.items():
        out[name] = {"mean_pp": float(point[name]), "ci95_pp": interval(boot[name]), "seed_pp": seeds_pp.tolist()}
    out["far_gap_supported"] = bool(out["far_gap"]["ci95_pp"][0] > 0)  # positive and its interval excludes zero
    out["rates"] = {}
    for arm in LEARNED:
        n, _ = month_band_tables(scores.hits[arm], band, geo["month"], mask)
        out["rates"][arm] = {"seen": n.sum(-2).tolist(), "rate": rates(n.sum(-2), den.sum(0)).tolist()}
    for arm in REFERENCES:
        if arm in scores.hits:
            n, _ = month_band_tables(scores.hits[arm], band, geo["month"], mask)
            n = n.sum(-2)
            out["rates"][arm] = {"seen": n.tolist(), "rate": rates(n, den.sum(0)).tolist(), "ci95": reference_interval(scores.hits[arm], band, geo["month"], mask)}
    return out


def reference_interval(hits: np.ndarray, band: np.ndarray, month: np.ndarray, mask, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """Per band 95% interval of a reference's rate, resampling months only (one controller, no seeds)"""
    num, den = month_band_tables(hits, band, month, mask)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(den), len(den)), minlength=len(den)) for _ in range(n_boot)])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (w @ num) / (w @ den)
    return [list(interval(r[:, b])) for b in range(4)]


# --------------------------------------------------------------------------------------------------- full report


def overall(scores: Scores, geo: dict) -> dict:
    """The original headline: visit_fraction, mean over launches (every launch has the same 32 slots)"""
    out = {}
    for arm, h in scores.hits.items():
        per = h.mean(axis=(-2, -1))  # (..., L)
        out[arm] = {"per_seed": per.mean(-1).tolist()} if arm in LEARNED else {"mean": float(per.mean())}
        if arm in LEARNED:
            out[arm]["mean"] = float(np.mean(per.mean(-1)))
    out["calibrated_minus_ble_pp"] = 100 * (out["cbottle_calibrated"]["mean"] - out["ble"]["mean"])
    return out


def sparse_cells(scores: Scores, geo: dict) -> list[dict]:
    """(arm, seed index, band) cells with fewer than SPARSE_HITS slots seen"""
    band = G.slot_band(geo)
    flagged = []
    for arm in LEARNED:
        n, _ = month_band_tables(scores.hits[arm], band, geo["month"])
        n = n.sum(-2)
        for k, b in zip(*np.nonzero(n < SPARSE_HITS)):
            flagged.append({"arm": arm, "seed_index": int(k), "band": G.SHORT[b], "seen": int(n[k, b])})
    for arm in REFERENCES:
        if arm in scores.hits:
            n, _ = month_band_tables(scores.hits[arm], band, geo["month"])
            for b in np.nonzero(n.sum(-2) < SPARSE_HITS)[0]:
                flagged.append({"arm": arm, "seed_index": None, "band": G.SHORT[b], "seen": int(n.sum(-2)[b])})
    return flagged


def analyse(scores: Scores, geo: dict, n_boot: int = N_BOOT) -> dict:
    """The whole targetdistance1 table set"""
    first = np.zeros(geo["windows"].shape[:3], bool)
    first[:, :, 0] = True
    result = {"source": scores.source, "n_boot": n_boot, "boot_seed": BOOT_SEED, "edges_km": list(G.EDGES_KM), "bands": list(G.BANDS),
              "geometry": G.counts(geo), "overall": overall(scores, geo), "all_windows": compare(scores, geo, None, n_boot=n_boot),
              "first_window": compare(scores, geo, first, n_boot=n_boot), "later_windows": compare(scores, geo, ~first, n_boot=n_boot),
              "sparse_cells": sparse_cells(scores, geo)}
    # edge handling: move one edge at a time by +-EDGE_SHIFT_KM (the primary uses the near band [e0, e1) and the far band [e2, inf))
    shifts = []
    for i, name in enumerate(("50", "150", "250")):
        for sign in (-1, 1):
            e = list(G.EDGES_KM)
            e[i] += sign * EDGE_SHIFT_KM
            c = compare(scores, geo, None, tuple(e), n_boot=min(n_boot, 2000))
            shifts.append({"edge_km": name, "shift_km": sign * EDGE_SHIFT_KM, "edges": e, "slots": c["slots"],
                           "primary_pp": c["primary"]["mean_pp"], "primary_ci95": c["primary"]["ci95_pp"],
                           "far_gap_pp": c["far_gap"]["mean_pp"], "far_gap_ci95": c["far_gap"]["ci95_pp"]})
    result["edge_sensitivity"] = shifts
    # leave one month out (point estimates)
    band = G.slot_band(geo)
    loo = []
    for m in sorted(set(geo["month"].tolist())):
        mask = (geo["month"] != m)[:, None, None] & np.ones_like(band, bool)
        nc, den = month_band_tables(scores.hits["cbottle_calibrated"], band, geo["month"], mask)
        nb, _ = month_band_tables(scores.hits["ble"], band, geo["month"], mask)
        s = statistics_from(nc.sum(-2), nb.sum(-2), den.sum(0))
        loo.append({"left_out_month": int(m), "primary_pp": float(s["primary"]), "far_gap_pp": float(s["far_gap"])})
    result["leave_one_month_out"] = loo
    return result
