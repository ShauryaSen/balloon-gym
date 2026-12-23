"""Monthly ERA5 records by name: where they live, which months a name covers, and when in a record a launch starts.

These are the records scripts/make_record.py builds from public ERA5 (balloongym.era5), one file per month:

    era5_tropics_<YYYY-MM>_l18_1h.npz   station keeping: 30S to 30N, 2 degrees, 18 levels (14.3 to 20.2 km), hourly
    era5_global_<YYYY-MM>_l6_3h.npz     the other tasks: 80S to 80N, 2 degrees, 6 levels (15.0 to 20.2 km), 3-hourly

Each covers its month plus the day before, so a persistence forecast (the truth 24 h earlier) exists from the month's
first hour. The benchmark's validation and test records are separate files (balloongym.splits).

A name is a month ("2021-03"), an inclusive range ("2020-06:2020-08"), a comma list, or one of PERIODS: "train",
"test" and "season" (one month each) or "sweep", a ten-day July 2021 record with every launch at hour 0.

The directory is $BALLOONGYM_RECORDS, else ~/.cache/balloongym.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import numpy as np

PERIODS = {"train": "2021-07", "test": "2022-07", "season": "2022-01"}
SWEEP_RECORDS = {"fleet": "era5_global_jul2021.npz", "station": "era5_tropics_jul2021_l18_1h.npz"}
HISTORY_HOURS = 24.0  # a persistence forecast needs the truth this long before the episode starts
MARGIN_HOURS = 12.0  # kept free after the episode: the planners look up to 12 h past its last step

_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def months(spec: str) -> list[str] | None:
    """The months a spec names, in order: a split ("train"), a month ("2021-03"), an inclusive range
    ("2020-06:2020-08") or a comma list of any of these; None if it is none of them (a path, "synthetic", ...)"""
    out: list[str] = []
    for part in str(spec).split(","):
        part = part.strip()
        if part in PERIODS:
            out.append(PERIODS[part])
        elif _MONTH.match(part):
            out.append(part)
        elif ":" in part and all(_MONTH.match(p) for p in part.split(":", 1)):
            lo, hi = part.split(":", 1)
            if hi < lo:
                raise ValueError(f"{part}: the range ends before it starts")
            year, month = map(int, lo.split("-"))
            while f"{year:04d}-{month:02d}" <= hi:
                out.append(f"{year:04d}-{month:02d}")
                year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        else:
            return None
    return list(dict.fromkeys(out))


def day_of_year(where: str) -> float | None:
    """The day of the year at the first named month's record's hour 0 (00 UTC on the day before the month), for
    the powered balloon's sun; None for anything that is not a split or a month"""
    import datetime as dt

    named = months(where) if isinstance(where, str) else None
    if not named:
        return None
    first = dt.date.fromisoformat(named[0] + "-01") - dt.timedelta(days=1)
    return float(first.timetuple().tm_yday)


def root() -> Path:
    """The records directory: $BALLOONGYM_RECORDS, else ~/.cache/balloongym"""
    return Path(os.environ.get("BALLOONGYM_RECORDS", "~/.cache/balloongym")).expanduser()


def family(task_name: str) -> str:
    """"station" or "fleet": which kind of record a task flies"""
    return "station" if task_name == "station_keeping" else "fleet"


def record_name(task_name: str, month: str) -> str:
    """The file name of a task's monthly record"""
    if family(task_name) == "station":
        return f"era5_tropics_{month}_l18_1h.npz"
    return f"era5_global_{month}_l6_3h.npz"


def sweep_root() -> Path:
    """The directory of the "sweep" records: $BALLOONGYM_SWEEP_RECORDS, else root()"""
    return Path(os.environ.get("BALLOONGYM_SWEEP_RECORDS", root())).expanduser()


def path(task_name: str, split: str) -> Path:
    """The record a task flies in a split (one of PERIODS), a month ("2021-03"), or "sweep" (in
    $BALLOONGYM_SWEEP_RECORDS, else the records directory)"""
    if split == "sweep":
        return sweep_root() / SWEEP_RECORDS[family(task_name)]
    named = months(split)
    if not named or len(named) != 1:
        raise ValueError(f"no split or month {split!r}: one of {', '.join([*PERIODS, 'sweep'])}, or YYYY-MM")
    return root() / record_name(task_name, named[0])


def paths(task_name: str, spec: str) -> list[Path]:
    """Every record a spec names (a split, a month, a range or a list), in order"""
    named = months(spec)
    if not named:
        raise ValueError(f"{spec!r} names no months: a split, YYYY-MM, YYYY-MM:YYYY-MM, or a comma list")
    return [root() / record_name(task_name, m) for m in named]


def need(task_name: str, spec: str) -> list[Path]:
    """Every record a spec names; FileNotFoundError says how to build one that is not there"""
    found = paths(task_name, spec) if spec != "sweep" else [path(task_name, spec)]
    lost = [p for p in found if not p.exists()]
    if lost:
        build = "" if spec == "sweep" else f"build it with scripts/make_record.py --month {spec}, or "
        raise FileNotFoundError(f"no record at {lost[0]} ({len(lost)} missing): {build}set BALLOONGYM_RECORDS to the folder that holds it")
    return found


def missing(task_name: str, spec: str) -> list[Path]:
    return [p for p in paths(task_name, spec) if not p.exists()]


def start_window(episode_hours: float, hours: np.ndarray) -> tuple[float, float]:
    """The earliest and latest start an episode of this length can have in a record with these frame times"""
    lo = float(hours[0]) + HISTORY_HOURS
    hi = float(hours[-1]) - episode_hours - MARGIN_HOURS
    if hi < lo:
        warnings.warn(f"the record is too short for {HISTORY_HOURS:g} h of history before a {episode_hours:g} h episode and "
                      f"{MARGIN_HOURS:g} h after it; a persistence forecast is partly the record's first frame", stacklevel=2)
        lo, hi = float(hours[0]), float(hours[-1]) - episode_hours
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
    record must exist; "sweep" starts every launch at hour 0"""
    from balloongym import wind as winds

    if where == "synthetic":
        return winds.synthetic(), "synthetic", "spread"
    named = months(where)
    if named and len(named) > 1:
        raise ValueError(f"{where!r} is several months: fly them with gym.make(wind=...), or evaluate one at a time")
    if where == "sweep" or named:
        record = need(task_name, where)[0]
        return winds.load(str(record)), str(record), "zero" if where == "sweep" else "spread"
    return winds.load(where), where, "spread"
