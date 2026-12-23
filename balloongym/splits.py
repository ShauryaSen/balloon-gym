"""The benchmark's fixed launches: which weather windows each split flies and which launch seeds fly in each.

    test2022    the test: 12 windows of 2022, one per month, each 240 h of ERA5 from 00 UTC on the 16th, 6-hourly.
                Month m flies launch seeds 32 (m - 1) + i, i = 0..31: 384 launches.
    valid2021   validation, for choosing checkpoints and settings: the same windows in 2021, 128 launches
                (seeds 200,000 to 200,127 split across the 12 windows).

A launch is fixed by its seed and its window alone: start time (records.start_hours), place, station or region,
balloons, sites. Every controller and every task flies the same launches. Training uses other years and seeds
from 100,000 up. Nothing about the test is used to choose a setting, so no setting is read from a test record:
the forecast-error scale is the fixed tasks.FORECAST_SIGMA_MS.

A window's record is <folder>/era5_tropics_<YYYY-MM>_l18_6h.npz (balloongym.wind.load's format): 241
frames from hour 0 to 240, 18 levels, 1 degree from 30S to 30N, all longitudes. scripts/transfer_records.py
builds them (test2022 into era5_test_coarse/, valid2021 into era5_val/).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOW_HOURS = 240.0
STEP_HOURS = 6.0
LAUNCHES_PER_MONTH = 32


@dataclass(frozen=True)
class Window:
    start: dt.datetime  # the record's hour 0
    seeds: tuple[int, ...]

    @property
    def file(self) -> str:
        """The record's file name"""
        return f"era5_tropics_{self.start:%Y-%m}_l18_6h.npz"


@dataclass(frozen=True)
class Split:
    name: str
    windows: tuple[Window, ...]

    @property
    def seeds(self) -> list[int]:
        """Every launch seed of the split, window by window"""
        return [s for w in self.windows for s in w.seeds]


def _monthly(year: int, seeds_per_month) -> tuple[Window, ...]:
    return tuple(Window(dt.datetime(year, m, 16), tuple(int(s) for s in seeds)) for m, seeds in zip(range(1, 13), seeds_per_month))


TEST = Split("test2022", _monthly(2022, [range(LAUNCHES_PER_MONTH * m, LAUNCHES_PER_MONTH * (m + 1)) for m in range(12)]))
VALID = Split("valid2021", _monthly(2021, np.array_split(np.arange(200_000, 200_128), 12)))
SPLITS = {s.name: s for s in (TEST, VALID)}


def get(split: str | Split) -> Split:
    """The split of this name (test2022 or valid2021)"""
    if isinstance(split, Split):
        return split
    if split not in SPLITS:
        raise ValueError(f"no split {split!r}: one of {', '.join(SPLITS)}")
    return SPLITS[split]


def record_path(records: str | Path, window: Window) -> Path:
    """The path of a window's record in the folder `records`"""
    path = Path(records).expanduser() / window.file
    if not path.exists():
        raise FileNotFoundError(f"no record {path}: build it with scripts/transfer_records.py")
    return path
