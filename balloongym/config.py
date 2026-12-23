"""One configuration for each benchmark mission: its settings in five categories, and how it is evaluated.

    import balloongym as bg
    ref = bg.reference("area_coverage")              # the reference configuration, versioned
    two = ref.replace(n_balloons=2)                  # or bg.config("area_coverage", n_balloons=2)
    two.label, two.diff(ref)                         # "custom", {"balloon.n_balloons": (2, 4)}
    mission = two.build()                            # what bg.task("area_coverage", n_balloons=2) gives
    two.save("two.json"); bg.Config.load("two.json") == two
    res = two.evaluate("greedy_steering", records="records/era5_test_coarse", out="steer.json")   # scores and provenance

Categories (CATEGORIES), each holding settings under the names bg.task and gym.make take:

    mission       objective, duration, scoring geometry, sites and their windows
    balloon       dynamics, physical limits, count, initial formation
    environment   launch place and time, weather source
    information   forecast, sensing, what each balloon may read
    controller    decision interval, memory, action form; the reference controllers' own settings

and evaluation: the launch split, explicit seeds (None: the split's own) and the metric.

Station keeping's settings are make_task's (balloongym.tasks), the fleet missions' are the fields of
missions.FleetConfig and missions.Mission. A value with two names is held under one of them: physics="powered" as "ble",
planning="independent" as "own", sharing="private" as "own" and, on the fleet missions, sharing="shared" as "fleet".

The label is "reference" when every evaluation condition equals the mission's reference (REFERENCE_VERSION),
else "custom". Settings in RECIPE belong to one reference controller (greedy steering, model predictive control) and
change nothing another controller sees: diff shows them, the label ignores them. Both the test (test2022) and
validation (valid2021) launch lists are reference lists; a subset of either is custom.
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
from balloongym.missions import FLEET
from balloongym.tasks import Task, make_task

REFERENCE_VERSION = "1"  # bump with any change to a reference value; old results keep their version
BENCHMARK = ("station_keeping", "area_coverage", "targeted_observation")
CATEGORIES = ("mission", "balloon", "environment", "information", "controller")
METRIC = {"station_keeping": "twr50", "area_coverage": "coverage", "targeted_observation": "visit_fraction"}
METRICS = {"station_keeping": ("twr50",), "area_coverage": missions.METRICS["area"], "targeted_observation": missions.METRICS["targets"]}
WEATHER = "era5"  # the split's own ERA5 records (balloongym.splits); any other value is custom weather

STATION_OVERRIDES = ("arrival_km", "lat_band")  # the simulator TaskConfig fields that are settings
STRUCTURAL = ("name", "objective", "task", "balloon", "planner", "belief")  # Task fields make_task derives

STATION_CATEGORY = {
    "episode_hours": "mission", "arrival_km": "mission",
    "n_balloons": "balloon", "physics": "balloon",
    "starts": "environment", "day_of_year": "environment", "lat_band": "environment", "weather": "environment",
    "sigma_ms": "information", "sharing": "information", "kernel": "information", "forecast": "information",
    "physics_features": "information",
    "step_minutes": "controller", "planning": "controller",
    "station": "mission", "launch": "balloon",
    "launch_hours": "environment", "launch_utc": "environment", "record_utc": "environment",
}
FLEET_CATEGORY = {
    "episode_hours": "mission", "region_radius_km": "mission", "cell_km": "mission", "area_footprint_km": "mission",
    "n_sites": "mission", "target_footprint_km": "mission", "period_hours": "mission", "open_hours": "mission",
    "window_hours": "mission",
    "step_minutes": "balloon", "n_balloons": "balloon", "spread_km": "balloon", "climb_km_per_3h": "balloon", "physics": "balloon",
    "lat_min": "environment", "lat_max": "environment", "day_of_year": "environment", "weather": "environment",
    "sigma_ms": "information", "features": "information", "physics_features": "information",
    "decide_minutes": "controller", "memory": "controller", "action": "controller", "planning": "controller", "lookahead_hours": "controller",
    "plan_step_minutes": "controller", "n_altitudes": "controller", "proximity_km": "controller", "proximity_weight": "controller",
    "centre": "mission", "sites": "mission", "windows": "mission",
    "formation": "balloon", "launch": "balloon", "launch_centre": "balloon", "soc_floor": "balloon", "start_soc": "balloon",
    "energy_weight": "mission",
    "sharing": "information", "latency_hours": "information", "measure_minutes": "information", "forecast": "information",
    "launch_hours": "environment", "launch_utc": "environment", "record_utc": "environment",
}
RECIPE = {"station_keeping": frozenset({"planning"}),
          "area_coverage": frozenset({"planning", "lookahead_hours", "plan_step_minutes", "n_altitudes", "proximity_km", "proximity_weight"})}
RECIPE["targeted_observation"] = RECIPE["area_coverage"]

PINNED = {
    "station_keeping": {"n_balloons": 1, "episode_hours": 48.0, "step_minutes": 3.0, "arrival_km": 50.0, "physics": "kinematic"},
    "area_coverage": {"n_balloons": 4, "spread_km": 250.0, "region_radius_km": 500.0, "area_footprint_km": 100.0,
                      "episode_hours": 48.0, "decide_minutes": 60.0, "physics": "kinematic"},
    "targeted_observation": {"n_balloons": 4, "spread_km": 250.0, "region_radius_km": 500.0, "n_sites": 8, "open_hours": 6.0,
                             "period_hours": 12.0, "target_footprint_km": 50.0, "episode_hours": 48.0, "decide_minutes": 60.0,
                             "physics": "kinematic"},
}
"""The reference values the paper states; every other setting's reference is its default"""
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


def setting_names(mission: str) -> list[str]:
    """Every setting of a mission's configuration, in order"""
    if mission == "station_keeping":
        return [*_station_params(), *_station_fields(), *STATION_OVERRIDES, "weather"]
    names = [f.name for cls in (missions.FleetConfig, missions.Mission) for f in dataclasses.fields(cls)]
    return [*(n for n in names if n not in ("task", "cfg")), "weather"]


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


def _values(task: Task | missions.Mission) -> dict[str, Any]:
    """Every setting but the weather, read back from a Task or Mission"""
    if isinstance(task, missions.Mission):
        return {n: getattr(task.cfg if hasattr(task.cfg, n) else task, n) for n in setting_names(task.name) if n != "weather"}
    out = {n: getattr(task, n) for n in (*_station_params(), *_station_fields()) if n != "sigma_ms"}
    out |= {n: getattr(task.task, n) for n in STATION_OVERRIDES}
    return out | {"sigma_ms": _round(task.belief.sigma), "step_minutes": _round(task.step_minutes), "episode_hours": _round(task.episode_hours)}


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

    @staticmethod
    def _checked(mission: str, flat: dict[str, Any], evaluation: dict, version: str) -> Config:
        """The configuration of these settings, built once to check them and to hold each value under its stored name"""
        evaluation = _evaluation(mission, evaluation)
        built = Config(mission, _grouped(mission, flat), evaluation, version).build()
        return Config(mission, _grouped(mission, {**_values(built), "weather": flat["weather"]}), evaluation, version)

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
        return Config._checked(self.mission, flat, evaluation, self.version)

    # --- building ----------------------------------------------------------------------------------------------

    def build(self) -> Task | missions.Mission:
        """The Task (station keeping) or Mission (fleet missions) these settings describe, as bg.task builds it"""
        flat = {k: _frozen(v) for k, v in self.flat().items()}
        flat.pop("weather", None)
        if self.mission in FLEET:
            return missions.make_mission(self.mission, **flat)
        extra = {k: flat.pop(k) for k in _station_fields()}
        return dataclasses.replace(make_task(self.mission, **flat), **extra)

    @staticmethod
    def of(task: Task | missions.Mission, split: str | None = EVALUATION["split"], seeds=None) -> Config:
        """The configuration of a Task or Mission built elsewhere (bg.task, make_task); ValueError if it carries
        settings the configuration cannot hold"""
        name = getattr(task, "name", None)
        if name not in BENCHMARK:
            raise ValueError(f"not a benchmark mission: {name or task!r} (one of {BENCHMARK})")
        flat = {**_values(task), "weather": WEATHER}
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
            out.pop("evaluation.split", None)  # the validation and test launch lists are both reference lists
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
        return Config._checked(mission, flat, evaluation, str(data.get("version", REFERENCE_VERSION)))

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


def reference(mission: str, version: str = REFERENCE_VERSION) -> Config:
    """The mission's reference configuration evaluated on the 2022 test launches"""
    if mission not in BENCHMARK:
        raise ValueError(f"mission is one of {BENCHMARK}, not {mission!r}")
    if version != REFERENCE_VERSION:
        raise ValueError(f"this balloongym holds reference version {REFERENCE_VERSION}, not {version!r}")
    built = missions.make_mission(mission) if mission in FLEET else make_task(mission)
    flat = {**_values(built), **PINNED[mission], "weather": WEATHER}
    return Config(mission, _grouped(mission, flat), _evaluation(mission, dict(EVALUATION)), REFERENCE_VERSION)


def config(mission: str | Path | dict, **changes) -> Config:
    """A mission's reference configuration with `changes` (Config.replace), or a saved configuration's (a path or dict)"""
    if isinstance(mission, str) and mission in BENCHMARK:
        base = reference(mission)
    else:
        base = Config.load(mission)
    return base.replace(**changes) if changes else base
