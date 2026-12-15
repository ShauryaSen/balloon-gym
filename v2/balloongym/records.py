"""Where the ERA5 records live, which period each benchmark split flies, and when in a record an episode starts.

Records (built by scripts/make_record.py from ARCO ERA5, model levels 49 to 66):

    era5_global_<YYYY-MM>_l6_3h.npz     the fleet tasks: 80S to 80N, 2 degrees, every third level (6, 15.0 to
                                        20.2 km), 3-hourly. The sweeps' era5_global_jul2021.npz in form
    era5_tropics_<YYYY-MM>_l18_1h.npz   station keeping: 30S to 30N, 2 degrees, all 18 levels (14.3 to 20.2 km),
                                        hourly. The fidelity sweep's era5_tropics_jul2021_l18_1h.npz in form

Each covers its month plus the day before it, so a persistence forecast (the truth 24 h earlier) exists from
the month's first hour.

Splits (PERIODS): training flies one month, testing a month a year later in the same season, and the season
setting the opposite season. "sweep" is the 240 h records every sweep so far flew (2021-07-16), with every
episode at hour 0, so balloongym's numbers can be checked against the sweeps' rows.

The directory is $BALLOONGYM_RECORDS, else ~/balloon-records.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

PERIODS = {"train": "2021-07", "test": "2022-07", "season": "2022-01"}
SWEEP_RECORDS = {"fleet": "era5_global_jul2021.npz", "station": "era5_tropics_jul2021_l18_1h.npz"}
HISTORY_HOURS = 24.0  # a persistence forecast needs the truth this long before the episode starts
MARGIN_HOURS = 12.0  # kept free after the episode: the reference MPC looks up to 12 h past its last step


def day_of_year(where: str) -> float | None:
    """The day of the year at a split's record's hour 0 (00 UTC on the day before its month), for the sun under
    physics="ble"; None for anything else"""
    import datetime as dt

    if where not in PERIODS:
        return None
    first = dt.date.fromisoformat(PERIODS[where] + "-01") - dt.timedelta(days=1)
    return float(first.timetuple().tm_yday)


def root() -> Path:
    """The records directory: $BALLOONGYM_RECORDS, else ~/balloon-records"""
    return Path(os.environ.get("BALLOONGYM_RECORDS", Path.home() / "balloon-records")).expanduser()


def family(task_name: str) -> str:
    """"station" or "fleet": which kind of record a task flies"""
    return "station" if task_name == "station_keeping" else "fleet"


def record_name(task_name: str, month: str) -> str:
    """The file name of a task's monthly record"""
    if family(task_name) == "station":
        return f"era5_tropics_{month}_l18_1h.npz"
    return f"era5_global_{month}_l6_3h.npz"


def sweep_root() -> Path:
    """The sweeps' records directory: $BALLOONGYM_SWEEP_RECORDS, else root()"""
    return Path(os.environ.get("BALLOONGYM_SWEEP_RECORDS", root())).expanduser()


def path(task_name: str, split: str) -> Path:
    """The record a task flies in a split: one of PERIODS, or "sweep" (in $BALLOONGYM_SWEEP_RECORDS, else the
    records directory)"""
    if split == "sweep":
        return sweep_root() / SWEEP_RECORDS[family(task_name)]
    if split not in PERIODS:
        raise ValueError(f"no split {split!r}: one of {', '.join([*PERIODS, 'sweep'])}")
    return root() / record_name(task_name, PERIODS[split])


def start_window(episode_hours: float, hours: np.ndarray) -> tuple[float, float]:
    """The earliest and latest start an episode of this length can have in a record with these frame times"""
    lo = float(hours[0]) + HISTORY_HOURS
    hi = float(hours[-1]) - episode_hours - MARGIN_HOURS
    if hi < lo:
        lo, hi = float(hours[0]), float(hours[-1]) - episode_hours  # a short record: no history kept
    if hi < lo:
        raise ValueError(f"the record covers {float(hours[-1] - hours[0]):.0f} h, shorter than a {episode_hours:.0f} h episode")
    return lo, hi


def start_hours(seed: int, episode_hours: float, hours: np.ndarray) -> float:
    """When launch `seed` starts: a frame time drawn uniformly from the start window, fixed by the seed alone, so
    every controller flies the same launch at the same time"""
    lo, hi = start_window(episode_hours, hours)
    step = float(hours[1] - hours[0])
    n = int(np.floor((hi - lo) / step + 1e-6)) + 1
    pick = np.random.default_rng([int(seed), 0x5EED]).integers(n)
    return lo + step * float(pick)


def open_wind(task_name: str, where: str):
    """(wind, what it is, the starts it is flown with) for a split, "synthetic" or a record path. A split's
    record must exist; "sweep" flies every launch at hour 0, as the sweeps did"""
    from balloongym import wind as winds

    if where == "synthetic":
        return winds.synthetic(), "synthetic", "spread"
    if where in PERIODS or where == "sweep":
        record = path(task_name, where)
        if not record.exists():
            raise SystemExit(f"no record at {record}: build it with scripts/make_record.py, or set BALLOONGYM_RECORDS")
        return winds.load(str(record)), str(record), "zero" if where == "sweep" else "spread"
    return winds.load(where), where, "spread"
