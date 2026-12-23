"""Provenance: every score carries the configuration it was flown under and what is needed to replay it.

    import balloongym as bg
    out = bg.evaluate_config(bg.reference("station_keeping"), "drift", records="records/era5_test_coarse", out="drift.json")
    out["results"]       # evaluate_split's per-launch arrays, unchanged
    out["provenance"]    # what was flown, also written to drift.json; bg.Config.load("drift.json") replays it

bg.evaluate and bg.evaluate_split write the same file when given out= (their return values are unchanged).
A provenance holds:

    config       the resolved configuration of the run (Config.resolve): settings by category, evaluation, the
                 changes from the mission's reference
    label        "reference" or "custom": custom when any evaluation condition differs, including weather that is
                 not the split's own records or a subset of the split's launches
    records      each record flown: file name, its hour-0 time, sha256 of the file (a wind passed in memory: of its
                 arrays)
    seeds        the launch seeds, which fix launch, start time, forecast error and flight for every controller
    controller   its name, its version (yours, controller_version=; the package's for a built-in), the sha256 of
                 its params, and any other controller settings given; kept apart from the evaluation conditions
    launches     per launch: seed, record, start hour and UTC time, each balloon's start (lat, lon, altitude), the
                 station, goals or region centre and sites, and every per-launch result (score, value, ...)

RECORD_SHA256 lists the published records' hashes. A listed record whose file hashes differently makes the run
custom. It is empty until the split records are published, so until then the label trusts the records folder,
except where a record contradicts its window (record_mismatch): its own start_time is not the window's, its declared
source is not ERA5, or it carries a forecast other than the reference's (24 h persistence of its own truth, which
the published records leave to wind.load). Any of these makes the run custom, with the reason in "notes".

A controller that reads the true wind (PRIVILEGED: mpc_truth, hindsight) is a privileged diagnostic, not a
comparison under the reference's information: its run is custom and its controller entry says "privileged".
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from balloongym import missions, splits
from balloongym.config import WEATHER, Config, _plain
from balloongym.tasks import Task
from balloongym.wind import Wind

FORMAT = "balloongym.provenance"
RECORD_SHA256: dict[str, str] = {}  # file name -> sha256 of the published record
REFERENCE_SOURCE = "ERA5"  # a record that declares a source must name this one to count as the split's own
REFERENCE_FORECAST_LAG_HOURS = 24.0  # the reference forecast: the truth this many hours earlier (wind.persistence)
PRIVILEGED = {"mpc_truth": "plans on the true wind", "hindsight": "plans on the true wind for the whole flight"}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_arrays(tree) -> str:
    """The sha256 of a pytree's arrays (shapes, dtypes and bytes), e.g. a Wind or a policy's params"""
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        a = np.ascontiguousarray(np.asarray(leaf))
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _record_start(path: str | Path | None) -> dt.datetime | None:
    """A record's hour-0 time from its start_time entry, if it has one"""
    if path is None:
        return None
    with np.load(path) as f:
        if "start_time" not in f.files:
            return None
        return dt.datetime.fromisoformat(str(f["start_time"]))


def _record_source(path: str | Path) -> str | None:
    with np.load(path) as f:
        return str(f["source"]) if "source" in f.files else None


def forecast_kind(wind: Wind) -> str:
    """The forecast's kind: "persistence24", the reference's (the truth 24 h earlier, wind.persistence), else "other"."""
    from balloongym.wind import persistence

    reference = persistence(wind.truth, REFERENCE_FORECAST_LAG_HOURS)
    a, b = np.asarray(wind.earlier.uv), np.asarray(reference.uv)
    same = a.shape == b.shape and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in
                                      zip(wind.earlier[:4], reference[:4])) and np.allclose(a, b, rtol=0.0, atol=1e-6)
    return "persistence24" if same else "other"


def record_mismatch(info: dict, start: dt.datetime | None) -> list[str]:
    """Why a split record is not the window's reference weather, from what the record itself says (empty: nothing)"""
    out = []
    own = info.get("record_start_time")
    if own is not None and start is not None and dt.datetime.fromisoformat(own) != start:
        out.append(f"{info['file']} starts at {own}, its window at {start.isoformat()}")
    source = info.get("source")
    if source is not None and REFERENCE_SOURCE.lower() not in source.lower():
        out.append(f"{info['file']} declares source {source!r}, not {REFERENCE_SOURCE}")
    if info.get("forecast") not in (None, "persistence24"):
        out.append(f"{info['file']} carries a forecast other than 24 h persistence of its truth")
    return out


def _balloons(lat, lon, altitude_km) -> list[dict]:
    return [{"lat": float(a), "lon": float(b), "altitude_km": float(c)}
            for a, b, c in zip(np.atleast_1d(np.asarray(lat)), np.atleast_1d(np.asarray(lon)), np.atleast_1d(np.asarray(altitude_km)))]


def launch_rows(task: Task | missions.Mission, wind: Wind, seeds) -> list[dict]:
    """Each seed's launch as every controller flies it: start hour, balloons, and the station, goals or region"""
    from balloongym.env import draw_mission_for

    rows = []
    for seed in seeds:
        if isinstance(task, missions.Mission):
            d = missions.draw(int(seed), task.cfg, wind)
            row = {"seed": int(seed), "start_hours": float(np.asarray(d.start.hours)[0]),
                   "balloons": _balloons(d.start.lat, d.start.lon, d.start.altitude_km),
                   "region_centre": {"lat": float(d.lat0), "lon": float(d.lon0)}}
            if task.task == "targets":
                row["sites"] = [{"lat": float(a), "lon": float(b), "windows": np.asarray(w, float).tolist()}
                                for a, b, w in zip(d.site_lat, d.site_lon, d.windows)]
        else:
            m = draw_mission_for(task, wind.truth, int(seed))
            row = {"seed": int(seed), "start_hours": float(np.asarray(m.starts.hours)[0]),
                   "balloons": _balloons(m.starts.lat, m.starts.lon, m.starts.altitude_km)}
            points = [{"lat": float(a), "lon": float(b)} for a, b in zip(np.asarray(m.targets_lat), np.asarray(m.targets_lon))]
            row["station" if task.objective == "station" else "targets"] = points[0] if task.objective == "station" else points
        rows.append(row)
    return rows


def piece(task: Task | missions.Mission, wind: Wind, seeds, results: dict, record: str | Path | None = None,
          start: dt.datetime | None = None) -> dict:
    """One wind's share of a run: the record (name, hour-0 time, sha256) and its launches with their results"""
    seeds = [int(s) for s in seeds]
    own = _record_start(record)
    start = start or own
    if record is not None:
        info = {"file": Path(record).name, "sha256": sha256_file(record), "kind": "file"}
        info["record_start_time"] = own.isoformat() if own else None
        info["source"] = _record_source(record)
    else:
        info = {"file": None, "sha256": sha256_arrays(wind), "kind": "arrays"}
    info["start_time"] = start.isoformat() if start else None
    info["forecast"] = forecast_kind(wind)
    if record is not None:
        info["mismatch"] = record_mismatch(info, start)
    declared = (task.cfg if isinstance(task, missions.Mission) else task).record_utc
    if declared and start is not None and dt.datetime.fromisoformat(declared) != start:
        info["timing"] = (f"record_utc {declared} is not this record's hour 0 ({start.isoformat()}): launch_utc was "
                          "placed against the configuration's hour 0, not the record's")
    rows = launch_rows(task, wind, seeds)
    for i, row in enumerate(rows):
        row["record"] = info["file"]
        row["start_utc"] = (start + dt.timedelta(hours=row["start_hours"])).isoformat() if start else None
        for key, values in results.items():
            v = np.asarray(values)
            if v.ndim and len(v) == len(seeds):
                x = v[i].item() if hasattr(v[i], "item") else v[i]
                row.setdefault("results", {})[key] = None if isinstance(x, float) and np.isnan(x) else x
    return {"record": info, "launches": rows}


def _named_split(windows: list) -> str | None:
    """The benchmark split holding every one of these windows (each its window's launches or some of them), if one does"""
    for split in splits.SPLITS.values():
        own = {w.start: set(w.seeds) for w in split.windows}
        if all(w.start in own and set(w.seeds) <= own[w.start] for w in windows):
            return split.name
    return None


def controller_info(controller, params=None, version: str | None = None, **settings) -> dict:
    """Who flew: name, version, sha256 of params, and other controller settings; not an evaluation condition"""
    from balloongym import __version__

    if isinstance(controller, str):
        name, version = controller, version or f"balloongym {__version__}"
    else:
        name = f"{getattr(controller, '__module__', '')}.{getattr(controller, '__qualname__', type(controller).__name__)}".lstrip(".")
    return {"name": name, "version": version, "params_sha256": None if params is None else sha256_arrays(params),
            "settings": {k: repr(v) for k, v in settings.items() if v is not None},
            "privileged": PRIVILEGED.get(controller) if isinstance(controller, str) else None}


def make(task: Task | missions.Mission | Config, controller, pieces: list[dict], windows: list | None = None, params=None,
         controller_version: str | None = None, **controller_settings) -> dict:
    """A run's provenance from its pieces. `windows` are the split windows flown (None: a wind passed directly)"""
    from balloongym import __version__

    notes = []
    try:
        base = task if isinstance(task, Config) else Config.of(task)
    except ValueError as e:
        base, notes = None, [str(e)]
    seeds = [row["seed"] for p in pieces for row in p["launches"]]
    altered = [p["record"]["file"] for p in pieces
               if p["record"]["file"] in RECORD_SHA256 and RECORD_SHA256[p["record"]["file"]] != p["record"]["sha256"]]
    if altered:
        notes.append(f"records differ from the published ones: {', '.join(altered)}")
    mismatched = [reason for p in pieces for reason in p["record"].get("mismatch", [])]
    notes += mismatched
    notes += [p["record"]["timing"] for p in pieces if p["record"].get("timing")]
    altered += [p["record"]["file"] for p in pieces if p["record"].get("mismatch")]
    who = controller_info(controller, params, controller_version, **controller_settings)
    if who["privileged"]:
        notes.append(f"{who['name']} {who['privileged']}: a privileged diagnostic, not a reference comparison")
    named = _named_split(windows) if windows else None
    run = None
    if base is not None:
        if named and not altered:
            full = sorted(seeds) == sorted(splits.get(named).seeds)
            run = base.replace(split=named, seeds=None if full else seeds)
        else:
            run = base.replace(weather="user" if base["weather"] == WEATHER else base["weather"], split=None, seeds=seeds)
    resolved = run.resolve() if run is not None else {"task": repr(task)}
    label = run.label if run is not None and not who["privileged"] else "custom"
    return _plain({"format": FORMAT, "balloongym": __version__, "label": label,
                   "config": resolved, "records": [p["record"] for p in pieces], "seeds": seeds,
                   "controller": who,
                   "launches": [row for p in pieces for row in p["launches"]], "notes": notes})


def write(path: str | Path, provenance: dict) -> Path:
    path = Path(path)
    path.write_text(json.dumps(provenance, indent=1) + "\n")
    return path


def read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def evaluate_config(cfg: Config, controller, records=None, wind: Wind | None = None, out=None, controller_version: str | None = None,
                    **kwargs) -> dict:
    """Fly `controller` under `cfg`: on its split's records (records=, the folder; cfg's seeds a subset of the
    split's) or on one wind (wind=, cfg's seeds or the first 32). {"results": per-launch arrays as evaluate_split
    or evaluate gives them, "provenance": the run's provenance, written to `out` if given}"""
    from balloongym import benchmark

    if (records is None) == (wind is None):
        raise ValueError("give records= (the folder holding the split's records) or wind=, not both")
    task = cfg.build()
    params = kwargs.get("params")
    extra = {k: v for k, v in kwargs.items() if k not in ("params", "log")}
    seeds = cfg.evaluation.get("seeds")
    if records is not None:
        if cfg.evaluation.get("split") is None:
            raise ValueError("this configuration names no split: set split= or fly it with wind=")
        split = subset(cfg.evaluation["split"], seeds)
        results, pieces = benchmark._evaluate_windows(task, controller, split, records, keep=True, **kwargs)
        prov = make(cfg, controller, pieces, list(split.windows), params, controller_version, **extra)
    else:
        seeds = tuple(range(32)) if seeds is None else seeds
        results = benchmark.evaluate(task, wind, controller, seeds=seeds, **kwargs)
        prov = make(cfg, controller, [piece(task, wind, seeds, results)], None, params, controller_version, **extra)
    if out is not None:
        write(out, prov)
    return {"results": results, "provenance": prov}


def subset(split: str | splits.Split, seeds=None) -> splits.Split:
    """The split, or its windows cut to `seeds` (each a launch of the split), windows without one dropped"""
    split = splits.get(split)
    if seeds is None:
        return split
    keep = {int(s) for s in seeds}
    outside = keep - set(split.seeds)
    if outside:
        raise ValueError(f"seeds {sorted(outside)[:5]} are not launches of {split.name}")
    windows = tuple(splits.Window(w.start, tuple(s for s in w.seeds if s in keep)) for w in split.windows)
    return splits.Split(f"{split.name}-subset", tuple(w for w in windows if w.seeds))
