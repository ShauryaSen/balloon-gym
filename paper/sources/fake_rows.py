"""FAKE score rows for testing build.py only. Never write these into paper/.

Each row has the schema of v2/scripts/transfer_eval.py and an extra "fake": true, which build.py refuses to publish
into paper/. Numbers are drawn at random around a level the caller picks; they say nothing about any experiment.
"""

import json
import zlib
from pathlib import Path

import numpy as np

MONTHS, PER_MONTH, N_MOVES = 12, 32, 960


def rows(policies: dict[str, int], seed: int = 0) -> list[dict]:
    """{policy name: mean ticks within 50 km} -> rows for every policy on all 384 launches, plus coast"""
    launch_level = np.random.default_rng(seed).integers(-60, 60, size=MONTHS * PER_MONTH)  # shared: pairs correlate
    out = []
    for name, level in {**policies, "coast": 100}.items():
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])  # each policy its own noise
        policy_level = 0 if name == "coast" else int(rng.integers(-20, 20))
        noise = rng.integers(-40, 40, size=MONTHS * PER_MONTH)
        for s in range(MONTHS * PER_MONTH):
            ticks = int(np.clip(level + policy_level + launch_level[s] + noise[s], 0, N_MOVES))
            if name == "coast":  # coast must be identical in every file
                ticks = int(np.clip(level + launch_level[s], 0, N_MOVES))
            month, launch = s // PER_MONTH + 1, s % PER_MONTH
            out.append({
                "fake": True, "policy": name, "params": None if name == "coast" else f"FAKE/{name}/params_best.npz",
                "source": "era5", "grid_deg": 1.0, "step_hours": 6.0, "file": f"FAKE_2022-{month:02d}.npz",
                "year": 2022, "month": month, "launch": launch, "launch_seed": s, "start_hours": float(launch),
                "start_time": f"2022-{month:02d}-16T00:00:00", "station_lat": 0.0, "station_lon": float(launch),
                "start_lat": 0.0, "start_lon": float(launch), "start_altitude_km": 17.0, "sigma_ms": 3.2,
                "ticks": ticks, "n_moves": N_MOVES, "twr50": ticks / N_MOVES})
    return out


def source_rows(source: str, level: int, seed: int = 0) -> list[dict]:
    """One global training source's file: <source>-s1..s5 and coast"""
    return rows({f"{source}-s{k}": level for k in range(1, 6)}, seed=seed)


def matched_rows(ble: int, era5: int, seed: int = 0) -> list[dict]:
    """The matched comparison's single file: ble_matched-s1..s5, era5_matched-s1..s5 and coast"""
    return rows({**{f"ble_matched-s{k}": ble for k in range(1, 6)},
                 **{f"era5_matched-s{k}": era5 for k in range(1, 6)}}, seed=seed)


def trained(source: str, box_exits: bool = False) -> list[dict]:
    """trained.json summaries for five seeds (matched arms also count training box exits)"""
    out = []
    for k in range(1, 6):
        x = {"fake": True, "source": source, "seed": k, "best_step": 100000 * k, "best_twr50": 0.2 + 0.01 * k,
             "last_twr50": 0.2, "transitions": 40_000_000}
        if box_exits:
            x.update(episode_ends=1000 + k, box_exits=600 + k)
        else:
            x["records_used"] = 3
        out.append(x)
    return out


def write(path: Path, items: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in items))
    return path
