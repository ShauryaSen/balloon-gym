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

Any month can be flown instead of a split: "2021-03", a range "2020-06:2020-08" (inclusive, every month in it) or
a list "2020-07,2021-07". A record per month is built by scripts/make_record.py --month with the same spec.

The directory is $BALLOONGYM_RECORDS, else ~/balloon-records.

A missing record is downloaded on first use from the Hugging Face dataset $BALLOONGYM_HUB (at revision
$BALLOONGYM_HUB_REVISION, else HUB_REVISION), else HUB, if one is set (pip install -e ".[hub]"); a month the hub
does not hold is built by scripts/make_record.py.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

PERIODS = {"train": "2021-07", "test": "2022-07", "season": "2022-01"}
SWEEP_RECORDS = {"fleet": "era5_global_jul2021.npz", "station": "era5_tropics_jul2021_l18_1h.npz"}
HISTORY_HOURS = 24.0  # a persistence forecast needs the truth this long before the episode starts
MARGIN_HOURS = 12.0  # kept free after the episode: the reference MPC looks up to 12 h past its last step
HUB = ""  # the Hugging Face dataset holding the split records (owner/name); empty until it is published
HUB_REVISION = "main"  # pin a tag once the records are published, so every user flies the same bytes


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
    the sun under physics="ble"; None for anything that is not a split or a month"""
    import datetime as dt

    named = months(where) if isinstance(where, str) else None
    if not named:
        return None
    first = dt.date.fromisoformat(named[0] + "-01") - dt.timedelta(days=1)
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


def hub() -> tuple[str, str]:
    return os.environ.get("BALLOONGYM_HUB", HUB), os.environ.get("BALLOONGYM_HUB_REVISION", HUB_REVISION)


def fetch(record: Path) -> bool:
    """Download a missing record from the hub into its place; True if it is there afterwards. Nothing is
    downloaded with no hub set, and a file the hub does not hold is left missing"""
    record = Path(record)
    if record.exists():
        return True
    repo, revision = hub()
    if not repo:
        return False
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError as e:
        raise SystemExit(f"{record.name} is on the hub {repo}: pip install -e \".[hub]\" to download it") from e
    record.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {record.name} from {repo}@{revision}", flush=True)
    try:
        hf_hub_download(repo, record.name, repo_type="dataset", revision=revision, local_dir=record.parent)
    except EntryNotFoundError:
        return False
    return record.exists()


def need(task_name: str, spec: str) -> list[Path]:
    """Every record a spec names, downloaded from the hub where missing; SystemExit naming what is still missing"""
    found = paths(task_name, spec) if spec != "sweep" else [path(task_name, spec)]
    lost = [p for p in found if not fetch(p)]
    if lost:
        repo, _ = hub()
        where = f"not on the hub {repo}" if repo else "no hub set (BALLOONGYM_HUB)"
        build = "" if spec == "sweep" else f": build with scripts/make_record.py --month {spec}"
        raise SystemExit(f"no record at {lost[0]} ({len(lost)} missing, {where}){build}, or set BALLOONGYM_RECORDS")
    return found


def missing(task_name: str, spec: str) -> list[Path]:
    return [p for p in paths(task_name, spec) if not p.exists()]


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
    named = months(where)
    if named and len(named) > 1:
        raise ValueError(f"{where!r} is several months: fly them with gym.make(wind=...), or evaluate one at a time")
    if where == "sweep" or named:
        record = need(task_name, where)[0]
        return winds.load(str(record)), str(record), "zero" if where == "sweep" else "spread"
    return winds.load(where), where, "spread"
