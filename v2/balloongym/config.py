"""One configuration for every benchmark mission, its settings in the paper's five categories.

    import balloongym as bg
    ref = bg.reference("area_coverage")              # the paper's reference configuration, versioned
    two = ref.replace(n_balloons=2)                  # or bg.config("area_coverage", n_balloons=2)
    two.label, two.diff(ref)                         # "custom", {"balloon.n_balloons": (2, 4)}
    mission = two.build()                            # the Mission (or station keeping's Task) bg.task gives
    two.save("two.json"); bg.Config.load("two.json") == two
    res = two.evaluate("steer", records="records/era5_test_coarse", out="steer.json")   # scores and provenance

Categories (CATEGORIES), each holding the underlying settings under their own names:

    mission       objective, duration, scoring geometry, sites and their windows
    balloon       dynamics, physical limits, count, initial formation
    environment   launch place and time, weather source
    information   forecast, sensing, what the belief keeps and shares
    controller    decision interval, memory, action form; the reference controllers' own settings

and evaluation: the launch split, explicit seeds (None: the split's own) and the metric.

Station keeping's settings are make_task's parameters, Task's own fields, the TaskConfig fields in
STATION_OVERRIDES and episode_hours; the fleet missions' are PilotConfig's and Mission's fields. Fields are read
with dataclasses.fields, so a new field is a setting at once, with its default as its reference value; one
missing from STATION_CATEGORY or FLEET_CATEGORY lands in "uncategorised" (tests/test_config.py fails on any).

The label is "reference" when every evaluation condition equals the mission's reference (REFERENCE_VERSION),
else "custom". Settings in RECIPE belong to one reference controller (the steering rule, the reference MPC's
planning) and change nothing another controller sees: diff shows them, the label ignores them. Both the test
(test2022) and validation (valid2021) launch lists are reference lists; a subset of either is custom.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from balloongym import missions, splits
from balloongym.tasks import Task, make_task

REFERENCE_VERSION = "1"  # bump with any change to a reference value; old results keep their version
BENCHMARK = ("station_keeping", "area_coverage", "targeted_observation")
FLEET = {"area_coverage": "area", "targeted_observation": "targets"}
CATEGORIES = ("mission", "balloon", "environment", "information", "controller")
METRIC = {"station_keeping": "twr50", "area_coverage": "coverage", "targeted_observation": "visit_fraction"}
METRICS = {"station_keeping": ("twr50",), "area_coverage": missions.METRICS["area"], "targeted_observation": missions.METRICS["targets"]}
WEATHER = "era5"  # the split's own ERA5 records (balloongym.splits); any other value is custom weather

STATION_OVERRIDES = ("arrival_km", "lat_band")  # the simulator TaskConfig fields station keeping exposes
STRUCTURAL = ("name", "objective", "task", "balloon", "planner", "belief")  # Task fields make_task derives

STATION_CATEGORY = {
    "episode_hours": "mission", "arrival_km": "mission",
    "n_balloons": "balloon", "physics": "balloon",
    "starts": "environment", "day_of_year": "environment", "lat_band": "environment", "weather": "environment",
    "sigma_ms": "information", "sharing": "information", "kernel": "information",
    "step_minutes": "controller", "planning": "controller",
    "station": "mission", "launch": "balloon",
    "launch_hours": "environment", "launch_utc": "environment", "record_utc": "environment",
}
FLEET_CATEGORY = {
    "episode_hours": "mission", "region_radius_km": "mission", "cell_km": "mission", "area_footprint_km": "mission",
    "n_sites": "mission", "target_footprint_km": "mission", "period_hours": "mission", "open_hours": "mission",
    "step_minutes": "balloon", "n_balloons": "balloon", "spread_km": "balloon", "climb_km_per_3h": "balloon", "physics": "balloon",
    "lat_min": "environment", "lat_max": "environment", "day_of_year": "environment", "weather": "environment",
    "sigma_ms": "information", "features": "information",
    "decide_minutes": "controller", "memory": "controller", "action": "controller", "lookahead_hours": "controller",
    "plan_step_minutes": "controller", "n_altitudes": "controller", "proximity_km": "controller", "proximity_weight": "controller",
    "centre": "mission", "sites": "mission", "windows": "mission",
    "formation": "balloon", "launch": "balloon", "launch_centre": "balloon", "soc_floor": "balloon", "start_soc": "balloon",
    "energy_weight": "mission",
    "sharing": "information", "latency_hours": "information", "measure_minutes": "information", "forecast": "information",
    "launch_hours": "environment", "launch_utc": "environment", "record_utc": "environment",
}
RECIPE = {"station_keeping": frozenset({"planning"}),
          "area_coverage": frozenset({"lookahead_hours", "plan_step_minutes", "n_altitudes", "proximity_km", "proximity_weight"})}
RECIPE["targeted_observation"] = RECIPE["area_coverage"]

PINNED = {
    "station_keeping": {"n_balloons": 1, "episode_hours": 48.0, "step_minutes": 3.0, "arrival_km": 50.0, "physics": "kinematic"},
    "area_coverage": {"n_balloons": 4, "spread_km": 250.0, "region_radius_km": 500.0, "area_footprint_km": 100.0,
                      "episode_hours": 48.0, "decide_minutes": 60.0, "physics": "kinematic"},
    "targeted_observation": {"n_balloons": 4, "spread_km": 250.0, "region_radius_km": 500.0, "n_sites": 8, "open_hours": 6.0,
                             "period_hours": 12.0, "target_footprint_km": 50.0, "episode_hours": 48.0, "decide_minutes": 60.0,
                             "physics": "kinematic"},
}
"""The reference values CONFIGURATIONS.md states; every other setting's reference is today's default"""
EVALUATION = {"split": splits.TEST.name, "seeds": None}


# --- where the settings come from ---------------------------------------------------------------------------------


def _station_params() -> list[str]:
    """make_task's named settings"""
    kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return [p.name for p in inspect.signature(make_task).parameters.values() if p.kind in kinds and p.name != "name"]


def _station_fields() -> list[str]:
    """Task's own settings that make_task does not take"""
    params = _station_params()
    return [f.name for f in dataclasses.fields(Task) if f.name not in STRUCTURAL and f.name not in params]


def _fleet_sources() -> dict[str, str]:
    """Each fleet setting's home: "pilot" (PilotConfig) or "mission" (Mission)"""
    out = {f.name: "pilot" for f in dataclasses.fields(missions.PilotConfig)}
    for f in dataclasses.fields(missions.Mission):
        if f.name in ("task", "cfg"):
            continue
        if f.name in out:
            raise TypeError(f"{f.name} is a field of both PilotConfig and Mission: the configuration needs one home per setting")
        out[f.name] = "mission"
    return out


def setting_names(mission: str) -> list[str]:
    """Every setting of a mission's configuration, in order"""
    if mission == "station_keeping":
        return list(dict.fromkeys([*_station_params(), *_station_fields(), *STATION_OVERRIDES, "episode_hours", "weather"]))
    return [*_fleet_sources(), "weather"]


def category_of(mission: str, name: str) -> str:
    """The category a setting belongs to; "uncategorised" for a field not yet in the mapping"""
    table = STATION_CATEGORY if mission == "station_keeping" else FLEET_CATEGORY
    return table.get(name, "uncategorised")


def _plain(value: Any) -> Any:
    """A JSON-ready copy: tuples as lists, numpy scalars as Python numbers"""
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return value.item()
    return value


def _frozen(value: Any) -> Any:
    """A setting value as the dataclasses hold it: lists back to tuples"""
    if isinstance(value, list):
        return tuple(_frozen(v) for v in value)
    return value


def _round(x: float) -> float:
    return float(round(float(x), 9))


def _station_values(task: Task) -> dict[str, Any]:
    """Station keeping's settings read back from a Task"""
    sig = inspect.signature(make_task).parameters
    task_fields = {f.name for f in dataclasses.fields(Task)}
    out: dict[str, Any] = {}
    for name in _station_params():
        if name == "n_balloons":
            out[name] = task.n_balloons
        elif name == "sigma_ms":
            out[name] = _round(task.belief.sigma)
        elif name == "step_minutes":
            out[name] = _round(task.step_minutes)
        elif name in task_fields:
            out[name] = getattr(task, name)
        else:
            out[name] = sig[name].default
    for name in _station_fields():
        out[name] = getattr(task, name)
    for name in STATION_OVERRIDES:
        out[name] = getattr(task.task, name)
    out["episode_hours"] = _round(task.episode_hours)
    return out


def _fleet_values(m: missions.Mission) -> dict[str, Any]:
    return {name: getattr(m.cfg if home == "pilot" else m, name) for name, home in _fleet_sources().items()}


def _grouped(mission: str, flat: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {c: {} for c in CATEGORIES}
    for name in setting_names(mission):
        out.setdefault(category_of(mission, name), {})[name] = _frozen(flat[name])
    return out


# --- the configuration -------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Config:
    """A benchmark mission's full configuration: settings by category, and how it is evaluated"""

    mission: str
    settings: dict  # {category: {setting: value}}
    evaluation: dict  # {"split": a splits name or None, "seeds": None (the split's) or a tuple of launch seeds}
    version: str = REFERENCE_VERSION

    # --- reading -----------------------------------------------------------------------------------------------

    def flat(self) -> dict[str, Any]:
        """Every setting by name, categories set aside"""
        return {k: v for group in self.settings.values() for k, v in group.items()}

    def __getitem__(self, name: str) -> Any:
        flat = self.flat()
        if name in flat:
            return flat[name]
        if name in self.evaluation:
            return self.evaluation[name]
        raise KeyError(f"{self.mission} has no setting {name!r}")

    @property
    def metric(self) -> str:
        return self.evaluation.get("metric", METRIC[self.mission])

    # --- changing ----------------------------------------------------------------------------------------------

    def replace(self, **changes) -> Config:
        """A copy with settings changed, by name (n_balloons=2), by category (balloon={"n_balloons": 2}) or in
        evaluation (split="valid2021", seeds=range(8), metric=..., or evaluation={...}). Checked by build()"""
        flat, evaluation = self.flat(), dict(self.evaluation)
        for key, value in changes.items():
            if key in CATEGORIES or key == "uncategorised":
                for name, v in dict(value).items():
                    if name not in self.settings.get(key, {}):
                        raise ValueError(f"{self.mission}'s {key} settings are {sorted(self.settings.get(key, {}))}, not {name!r}")
                    flat[name] = v
            elif key == "evaluation":
                evaluation.update(dict(value))
            elif key in ("split", "seeds", "metric"):
                evaluation[key] = value
            elif key in flat:
                flat[key] = value
            else:
                raise ValueError(f"{self.mission} has no setting {key!r}; its settings are {sorted(flat)}")
        new = Config(self.mission, _grouped(self.mission, flat), _evaluation(self.mission, evaluation), self.version)
        new.build()
        return new

    # --- building ----------------------------------------------------------------------------------------------

    def build(self) -> Task | missions.Mission:
        """The Task (station keeping) or Mission (fleet missions) these settings describe, as bg.task builds it"""
        flat = {k: _frozen(v) for k, v in self.flat().items()}
        flat.pop("weather", None)
        if self.mission in FLEET:
            homes = _fleet_sources()
            pilot = {k: v for k, v in flat.items() if homes.get(k) == "pilot"}
            rest = {k: v for k, v in flat.items() if homes.get(k) == "mission"}
            return missions.Mission(FLEET[self.mission], cfg=missions.PilotConfig(**pilot), **rest).check()
        params = {k: flat[k] for k in _station_params()}
        moves = flat["episode_hours"] * 60.0 / params["step_minutes"]
        if abs(moves - round(moves)) > 1e-6:
            raise ValueError(f"a {params['step_minutes']:g} min step does not divide a {flat['episode_hours']:g} h episode")
        overrides = {k: flat[k] for k in STATION_OVERRIDES}
        task = make_task(self.mission, **params, **overrides, n_moves=round(moves))
        extra = {k: flat[k] for k in _station_fields()}
        return dataclasses.replace(task, **extra) if extra else task

    @staticmethod
    def of(task: Task | missions.Mission, split: str | None = EVALUATION["split"], seeds=None) -> Config:
        """The configuration of a Task or Mission built elsewhere (bg.task, make_task); ValueError if it carries
        settings the configuration cannot hold"""
        if isinstance(task, missions.Mission):
            name = {v: k for k, v in FLEET.items()}[task.task]
            flat = _fleet_values(task)
        elif isinstance(task, Task) and task.name == "station_keeping":
            name, flat = "station_keeping", _station_values(task)
        else:
            raise ValueError(f"not a benchmark mission: {getattr(task, 'name', task)!r} (one of {BENCHMARK})")
        flat["weather"] = WEATHER
        cfg = Config(name, _grouped(name, flat), _evaluation(name, {"split": split, "seeds": seeds}))
        if cfg.build() != task:
            raise ValueError("this task has settings outside the configuration (e.g. a TaskConfig override other than "
                             f"{STATION_OVERRIDES}); it cannot be labelled or replayed")
        return cfg

    # --- comparing ---------------------------------------------------------------------------------------------

    def diff(self, other: Config) -> dict[str, tuple[Any, Any]]:
        """{"category.setting": (this value, other's value)} for every setting that differs, with "mission",
        "version" and "evaluation.<key>" where those differ"""
        out: dict[str, tuple[Any, Any]] = {}
        if self.mission != other.mission:
            out["mission"] = (self.mission, other.mission)
        if self.version != other.version:
            out["version"] = (self.version, other.version)
        mine, theirs = self.flat(), other.flat()
        for name in dict.fromkeys([*mine, *theirs]):
            a, b = mine.get(name), theirs.get(name)
            if not _same(a, b):
                out[f"{category_of(self.mission, name)}.{name}"] = (_plain(a), _plain(b))
        for key in dict.fromkeys([*self.evaluation, *other.evaluation]):
            a, b = self.evaluation.get(key), other.evaluation.get(key)
            if not _same(a, b):
                out[f"evaluation.{key}"] = (_plain(a), _plain(b))
        return out

    def changes(self) -> dict[str, tuple[Any, Any]]:
        """The evaluation conditions that differ from the mission's reference: (this value, the reference's)"""
        out = self.diff(reference(self.mission))
        recipe = RECIPE[self.mission]
        out = {k: v for k, v in out.items() if k.split(".", 1)[-1] not in recipe}
        if self.evaluation.get("split") in splits.SPLITS and self.evaluation.get("seeds") is None:
            out.pop("evaluation.split", None)  # the validation and test launch lists are both the paper's
        return out

    @property
    def label(self) -> str:
        """"reference" if every evaluation condition is the reference's, else "custom" """
        return "custom" if self.changes() else "reference"

    def __eq__(self, other) -> bool:
        return isinstance(other, Config) and not self.diff(other)

    __hash__ = None

    # --- writing -----------------------------------------------------------------------------------------------

    def resolve(self) -> dict[str, Any]:
        """Every resolved setting as plain values: settings by category, evaluation, what they derive (the
        simulator's settings, step counts, launch count), the label and the changes from the reference"""
        built = self.build()
        if isinstance(built, missions.Mission):
            derived = {"objective": built.task, "per_block": built.per_block, "n_decisions": built.n_decisions,
                       "samples": built.samples, "rate_cap_km_per_h": built.rate_cap, "footprint_km": built.footprint_km}
        else:
            derived = {"objective": built.objective, "n_moves": built.n_moves,
                       **{k: dataclasses.asdict(getattr(built, k)) for k in ("task", "balloon", "planner", "belief")}}
        split = self.evaluation.get("split")
        seeds = self.evaluation.get("seeds")
        derived["launches"] = len(seeds) if seeds is not None else (len(splits.get(split).seeds) if split in splits.SPLITS else None)
        return _plain({"format": "balloongym.config", "mission": self.mission, "version": self.version, "label": self.label,
                       "settings": self.settings, "evaluation": {**self.evaluation, "metric": self.metric},
                       "changes": {k: list(v) for k, v in self.changes().items()}, "derived": derived})

    def save(self, path: str | Path) -> Path:
        """Write resolve() as JSON; Config.load reads it back to an equal configuration"""
        path = Path(path)
        path.write_text(json.dumps(self.resolve(), indent=2, default=str) + "\n")
        return path

    @staticmethod
    def load(path_or_dict: str | Path | dict) -> Config:
        """A configuration from save's JSON, from a provenance file's "config", or from such a dict"""
        data = path_or_dict if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text())
        data = data.get("config", data)
        if "mission" not in data:
            raise ValueError("no configuration to replay: this run's task had settings outside the configuration "
                             f"(its provenance holds {sorted(data)})")
        mission = data["mission"]
        if mission not in BENCHMARK:
            raise ValueError(f"mission is one of {BENCHMARK}, not {mission!r}")
        base = reference(mission)
        flat = base.flat()
        for group in data["settings"].values():
            for name, value in group.items():
                if name not in flat:
                    raise ValueError(f"{mission} has no setting {name!r} (saved by another version of balloongym?)")
                flat[name] = _frozen(value)
        evaluation = {k: v for k, v in data.get("evaluation", {}).items() if not (k == "metric" and v == METRIC[mission])}
        cfg = Config(mission, _grouped(mission, flat), _evaluation(mission, evaluation), str(data.get("version", REFERENCE_VERSION)))
        cfg.build()
        return cfg

    # --- running -----------------------------------------------------------------------------------------------

    def evaluate(self, controller, records=None, wind=None, out=None, controller_version: str | None = None, **kwargs):
        """Fly `controller` under this configuration (balloongym.provenance.evaluate_config): {"results", "provenance"}"""
        from balloongym import provenance

        return provenance.evaluate_config(self, controller, records=records, wind=wind, out=out, controller_version=controller_version, **kwargs)


def _same(a: Any, b: Any) -> bool:
    a, b = _plain(a), _plain(b)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _evaluation(mission: str, given: dict) -> dict:
    """Evaluation settings, checked: split (a splits name, or None for a run on other weather), seeds, metric"""
    out = {"split": given.get("split", EVALUATION["split"]), "seeds": given.get("seeds")}
    if out["split"] is not None and out["split"] not in splits.SPLITS:
        raise ValueError(f"split is one of {', '.join(splits.SPLITS)} or None, not {out['split']!r}")
    if out["seeds"] is not None:
        out["seeds"] = tuple(int(s) for s in out["seeds"])
        if out["split"] is not None:
            own = splits.get(out["split"]).seeds
            outside = set(out["seeds"]) - set(own)
            if outside:
                raise ValueError(f"seeds {sorted(outside)[:5]} are not launches of {out['split']}")
            if sorted(out["seeds"]) == sorted(own):
                out["seeds"] = None  # every launch of the split, once each: the split itself (as provenance.make reads it)
    metric = given.get("metric", METRIC[mission])
    if metric not in METRICS[mission]:
        raise ValueError(f"{mission}'s metric is one of {METRICS[mission]}, not {metric!r}")
    if metric != METRIC[mission]:
        out["metric"] = metric
    unknown = set(given) - {"split", "seeds", "metric"}
    if unknown:
        raise ValueError(f"evaluation takes split, seeds and metric, not {sorted(unknown)}")
    return out


def _default(mission: str) -> Task | missions.Mission:
    if mission in FLEET:
        return missions.Mission(FLEET[mission]).check()
    return make_task(mission)


def reference(mission: str, version: str = REFERENCE_VERSION) -> Config:
    """The mission's reference configuration (PINNED over today's defaults), evaluated on the 2022 test launches"""
    if mission not in BENCHMARK:
        raise ValueError(f"mission is one of {BENCHMARK}, not {mission!r}")
    if version != REFERENCE_VERSION:
        raise ValueError(f"this balloongym holds reference version {REFERENCE_VERSION}, not {version!r}")
    built = _default(mission)
    flat = _fleet_values(built) if mission in FLEET else _station_values(built)
    flat.update(PINNED[mission])
    flat["weather"] = WEATHER
    return Config(mission, _grouped(mission, flat), _evaluation(mission, dict(EVALUATION)), REFERENCE_VERSION)


def config(mission: str | Path | dict, **changes) -> Config:
    """A mission's reference configuration with `changes` (Config.replace), or a saved configuration's (a path or dict)"""
    if isinstance(mission, str) and mission in BENCHMARK:
        base = reference(mission)
    else:
        base = Config.load(mission)
    return base.replace(**changes) if changes else base
