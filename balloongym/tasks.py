"""Station keeping's settings.

One balloon holds a point for 48 h, acting every 3 min (up, stay, down). It launches on the station, within 10
degrees of the equator, and is scored by the fraction of time within 50 km (TWR50). Several balloons hold the station
together: it counts as held while any of them is within the radius.

    import balloongym as bg
    task = bg.task("station_keeping", station=(2.0, 120.0), physics="powered")

make_task lists the settings. The fleet missions' are in balloongym.missions, and balloongym.config holds every
mission's reference configuration.

make_task also builds three experimental travel tasks (reach, max_distance, waypoints: 3 h moves for 6.25 days) that
are not part of the benchmark.
"""

from __future__ import annotations

import dataclasses
import inspect
from dataclasses import dataclass

from balloongym import launches
from balloongym.sim import fidelity
from balloongym.sim.config import BalloonConfig, BeliefConfig, PlannerConfig, TaskConfig

TASKS = ("station_keeping", "reach", "max_distance", "waypoints")
OBJECTIVE = {"station_keeping": "station", "reach": "reach", "max_distance": "escape", "waypoints": "targets"}
FLEET_HORIZON = 20  # moves the travel tasks' model predictive control plans ahead
FORECAST_SIGMA_MS = 3.2  # the error size the correction assumes, m/s per component: a day-old forecast's
DAY_OF_YEAR = 181.0  # the powered balloon's sun where nothing says the date


ALIASES = {"physics": {"powered": "ble"}, "sharing": {"private": "own", "fleet": "shared"}, "planning": {"independent": "own"}}
"""Other names a setting's value may be given by, and the value a Task stores"""


def stored(name: str, value):
    """The value a Task stores for setting `name` given as `value`: stored("physics", "powered") == "ble" """
    return ALIASES[name].get(value, value) if name in ALIASES else value


@dataclass(frozen=True)
class Task:
    """What make_task builds. The settings it takes are described there"""

    name: str
    objective: str  # the simulator's name for the task
    task: TaskConfig
    balloon: BalloonConfig
    planner: PlannerConfig  # model predictive control's
    belief: BeliefConfig  # its sigma is the forecast error's assumed size
    starts: str = "spread"
    kernel: str = ""  # a measured-kernel JSON for the correction; "" is the one fitted to ERA5 (env.MEASURED_KERNEL)
    sharing: str = "shared"  # "shared", "own" or "none"
    planning: str = "joint"  # "joint" or "own"
    physics: str = "kinematic"  # "kinematic" or "ble"
    day_of_year: float | None = None
    station: tuple[float, float] | None = None  # (lat, lon)
    launch: tuple[tuple[float, float, float], ...] = ()  # (lat, lon, altitude_km) per balloon; () draws it
    launch_hours: float | None = None
    launch_utc: str = ""
    record_utc: str = ""
    forecast: str = "given"  # "given" or "truth"
    physics_features: bool = True

    @property
    def placed(self) -> bool:
        """Some part of the launch is fixed rather than drawn"""
        return self.station is not None or bool(self.launch) or self.launch_hours is not None or bool(self.launch_utc)

    @property
    def observes_physics(self) -> bool:
        """The observation ends with the powered balloon's state (balloongym.physics.FEATURES entries)"""
        return self.physics == "ble" and self.physics_features

    @property
    def sun_day(self) -> float:
        """The day of the year at the record's hour 0 that the powered balloon's sun follows"""
        return DAY_OF_YEAR if self.day_of_year is None else self.day_of_year

    @property
    def episode_hours(self) -> float:
        return self.task.n_moves * self.balloon.step_hours

    @property
    def n_balloons(self) -> int:
        return self.task.n_agents

    @property
    def step_minutes(self) -> float:
        return self.balloon.step_hours * 60.0

    @property
    def n_moves(self) -> int:
        return self.task.n_moves

    @property
    def radius_km(self) -> float:
        return self.task.arrival_km


STEP_MINUTES = {"station_keeping": 3.0, "reach": 180.0, "max_distance": 180.0, "waypoints": 180.0}
STEP_RANGE = {"station_keeping": (1.0, 60.0), "reach": (30.0, 360.0), "max_distance": (30.0, 360.0), "waypoints": (30.0, 360.0)}
"""The steps a task takes. In more than an hour the wind carries a balloon about the station's radius; a travel task
below 30 min would condition its forecast on hundreds of readings a step"""
EPISODE_HOURS = {"station_keeping": 48.0, "reach": 150.0, "max_distance": 150.0, "waypoints": 150.0}
STATION_REPLAN_MINUTES = 72.0  # Pasetsky et al.'s replanning interval
FLEET_HORIZON_HOURS = FLEET_HORIZON * 3.0


def make_task(name: str, n_balloons: int = 1, sigma_ms: float | None = None, starts: str = "spread",
              step_minutes: float | None = None, sharing: str = "shared", planning: str = "joint", physics: str = "kinematic",
              day_of_year: float | None = None, station=None, launch=(), launch_hours: float | None = None, launch_utc: str = "",
              record_utc: str = "", episode_hours: float | None = None, forecast: str = "given", physics_features: bool = True,
              **task_overrides) -> Task:
    """The task `name` with its settings changed; every default is the reference value.

    Mission
        episode_hours     how long an episode lasts (48)
        arrival_km        the station's radius (50)
        station           (lat, lon); None puts it at the first balloon's launch
    Balloon
        n_balloons        balloons holding the station together
        physics           "kinematic": climbs as asked, up to a cap. "powered": a superpressure balloon with a valve, a
                          pump, a solar battery and safety layers (balloongym.physics)
        physics_features  False leaves the powered balloon's state out of the observation, so a policy trained on the
                          kinematic balloon can fly it
        launch            (lat, lon, altitude_km), one per balloon; () draws it from the launch seed
    Environment
        starts            "spread": each launch starts at its own time in the record. "zero": all at the record's first hour
        launch_hours      the start in hours into the record; or launch_utc (ISO 8601) with record_utc, the record's hour 0
        day_of_year       the day at the record's hour 0, for the powered balloon's sun; None is the record's own on a
                          benchmark split and in a month named to gym.make, else 181 (June 30)
        lat_band          the latitudes launches are drawn from ((-10, 10))
    Information
        forecast          "given": the wind's own forecast. "truth": the true wind
        sigma_ms          the forecast error's size the correction assumes, m/s per component (3.2). It does not change
                          the forecast: balloongym.with_forecast_error does
        sharing           whose readings correct a balloon's forecast: "shared" (every balloon's), "private" (its own)
                          or "none"
    Controller
        step_minutes      the time between actions (3). The climb rate and the planner's horizon keep their size in hours
        planning          model predictive control's: "joint" plans the balloons together, "independent" each alone

    Any other field of balloongym.sim.config.TaskConfig can be set too.
    """
    if name not in TASKS:
        raise ValueError(f"make_task builds {TASKS}, not {name!r}; balloongym.task builds every benchmark mission")
    sharing, planning, physics = stored("sharing", sharing), stored("planning", planning), stored("physics", physics)
    if sharing not in ("shared", "own", "none"):
        raise ValueError(f"sharing is 'shared', 'private' or 'none', not {sharing!r}")
    if planning not in ("joint", "own"):
        raise ValueError(f"planning is 'joint' or 'independent', not {planning!r}")
    if physics not in ("kinematic", "ble"):
        raise ValueError(f"physics is 'kinematic' or 'powered', not {physics!r}")
    if forecast not in ("given", "truth"):
        raise ValueError(f"forecast is 'given' or 'truth', not {forecast!r}")
    if name != "station_keeping" and (forecast == "truth" or sharing == "none"):
        raise ValueError("forecast='truth' and sharing='none' are station keeping's")
    if starts not in ("spread", "zero"):
        raise ValueError(f"starts is 'spread' or 'zero', not {starts!r}")
    if n_balloons < 1:
        raise ValueError("n_balloons is at least 1")
    fields = {f.name for f in dataclasses.fields(TaskConfig)}
    if unknown := sorted(set(task_overrides) - fields):
        own = [p for p in inspect.signature(make_task).parameters if p not in ("name", "task_overrides")]
        raise TypeError(f"{name} has no setting {', '.join(unknown)}; its settings are {', '.join([*own, 'arrival_km', 'lat_band'])}")
    placement = _placement(name, n_balloons, station, launch, launch_hours, launch_utc, record_utc)
    minutes = STEP_MINUTES[name] if step_minutes is None else float(step_minutes)
    lo, hi = STEP_RANGE[name]
    if not lo <= minutes <= hi:
        raise ValueError(f"{name} takes a step of {lo:g} to {hi:g} minutes, not {minutes:g}")
    length = EPISODE_HOURS[name] if episode_hours is None else float(episode_hours)
    moves = length * 60.0 / minutes
    if length <= 0 or abs(moves - round(moves)) > 1e-6:
        raise ValueError(f"a {minutes:g} min step does not divide a {length:g} h episode")
    hours = minutes / 60.0
    if name == "station_keeping":
        balloon, planner, task = fidelity.configs(fidelity.Cell("mpc", 0, "truth", 0.0, 1.0, fidelity.BASE_HORIZON_HOURS, "base"))
        horizon_hours, replan_minutes = fidelity.BASE_HORIZON_HOURS, STATION_REPLAN_MINUTES
    else:
        balloon, planner, task = BalloonConfig(), PlannerConfig(horizon=FLEET_HORIZON), TaskConfig(objective=OBJECTIVE[name])
        horizon_hours, replan_minutes = FLEET_HORIZON_HOURS, 180.0
    if minutes != STEP_MINUTES[name]:
        balloon = dataclasses.replace(balloon, step_hours=hours, climb_cap_km=balloon.climb_cap_km * hours / balloon.step_hours)
        planner = dataclasses.replace(planner, horizon=round(horizon_hours / hours), replan_every=max(1, round(replan_minutes / minutes)))
    task = dataclasses.replace(task, **{"n_agents": n_balloons, "n_moves": round(moves), **task_overrides})
    belief = dataclasses.replace(BeliefConfig(), sigma=FORECAST_SIGMA_MS if sigma_ms is None else float(sigma_ms))
    return Task(name, OBJECTIVE[name], task, balloon, planner, belief, starts, sharing=sharing, planning=planning, physics=physics,
                day_of_year=None if day_of_year is None else float(day_of_year), forecast=forecast, physics_features=bool(physics_features), **placement)


def _placement(name: str, n_balloons: int, station, launch, launch_hours, launch_utc: str, record_utc: str) -> dict:
    """make_task's explicit launch as Task fields, checked for form (the wind's own checks are env.place_mission's)"""
    station, launch = launches.as_tuple(station), launches.as_tuple(launch)
    if launch and not isinstance(launch[0], tuple):
        launch = (launch,)  # one balloon's (lat, lon, altitude_km)
    out = {"station": station, "launch": launch or (), "launch_hours": None if launch_hours is None else float(launch_hours),
           "launch_utc": str(launch_utc), "record_utc": str(record_utc)}
    if name != "station_keeping":
        if station is not None or launch or launch_hours is not None or launch_utc or record_utc:
            raise ValueError("station, launch, launch_hours, launch_utc and record_utc are station keeping's")
        return out
    if station is not None:
        launches.check_pair(station, "station")
    if launch:
        if len(launch) != n_balloons:
            raise ValueError(f"launch gives {len(launch)} balloons for n_balloons={n_balloons}")
        for i, point in enumerate(launch):
            launches.check_triple(point, f"launch[{i}]")
    launches.check_time(out["launch_hours"], out["launch_utc"], out["record_utc"])
    return out
