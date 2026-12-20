"""The benchmark's tasks, each a fixed set of the simulator's settings.

Two families, because the simulator has two control setups:

    station_keeping   one balloon holds a point for 2 days (balloongym.sim.station_env, decisions 54 and 57):
                      an action every 3 min (up, stay, down), BLE's observation and reward, launches within 10
                      degrees of the equator. Score: time within 50 km (TWR50). RL: QR-DQN (BLE's recipe).
                      Reference MPC: Pasetsky et al.'s setup, 12 h horizon, replan every 72 min, on the
                      forecast corrected by readings with the measured kernel.

    reach             get within 200 km of a goal 2,000 km downwind, and get there soon
    max_distance      get as far from launch as possible ("escape")
    waypoints         visit three points in a downwind chain, 2,000 km in all ("targets")
                      These three are the sweep's fleet objectives (balloongym.sim.fleet, decisions 45, 47, 48):
                      a climb every 3 h, 50 moves (6.25 days), launches 20N to 50N, one balloon or a fleet
                      sharing one belief. Cost is the objective's distance summed over the moves, in km (lower
                      is better); the reward is minus each move's cost per 1,000 km. RL: PPO (balloongym.sim.rl).
                      Reference MPC: the sweep's, 20-move horizon, on the GP belief around the forecast,
                      conditioned on every reading.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from balloongym import launches
from balloongym.sim import fidelity
from balloongym.sim.config import BalloonConfig, BeliefConfig, PlannerConfig, TaskConfig

TASKS = ("station_keeping", "reach", "max_distance", "waypoints")
OBJECTIVE = {"station_keeping": "station", "reach": "reach", "max_distance": "escape", "waypoints": "targets"}
FLEET_HORIZON = 20  # ExperimentConfig.new_objective_horizon: the sweep's MPC horizon for the fleet objectives
FORECAST_SIGMA_MS = 3.2  # the forecast error's size, m/s per component (a day-old forecast): fixed, never read from a record


@dataclass(frozen=True)
class Task:
    name: str
    objective: str  # the simulator's name for it
    task: TaskConfig
    balloon: BalloonConfig
    planner: PlannerConfig  # the reference MPC's
    belief: BeliefConfig  # the forecast error (fleet tasks); its sigma is the error's size
    starts: str = "spread"  # "spread": each launch starts at its own time in the record (records.start_hours);
    # "zero": every launch at the record's first hour, as every sweep flew
    kernel: str = ""  # station keeping: a measured-kernel JSON for the belief ("" is the ERA5 one, env.MEASURED_KERNEL);
    # balloongym.kernels.fit_task sets it to one fitted to the wind flown
    sharing: str = "shared"  # a fleet's belief: "shared" (every balloon's readings, the cooperative belief) or "own"
    planning: str = "joint"  # the reference MPC: "joint" (the fleet planned together) or "own" (each balloon alone)
    # balloongym.cooperation explains the four combinations
    physics: str = "kinematic"  # the balloon: "kinematic" (the simulator's: climbs as asked, up to a cap) or "ble" (BLE's
    # superpressure balloon with valve, compressor, battery and sun: balloongym.physics)
    day_of_year: float = 181.0  # with physics="ble": the day of the year at the record's hour 0 (00 UTC), for the sun
    # station keeping's explicit launch (balloongym.launches); unset, each part is drawn from the seed as above
    station: tuple[float, float] | None = None  # (lat, lon); None is the launch's own point (balloon 0's)
    launch: tuple[tuple[float, float, float], ...] = ()  # (lat, lon, altitude_km) per balloon; () draws it (on the station)
    launch_hours: float | None = None  # the start on the record's hour axis; None is by `starts`
    launch_utc: str = ""  # or the start in UTC (ISO 8601), with record_utc
    record_utc: str = ""  # the record's hour 0 in UTC (launches.hour_zero); a Wind carries no time origin

    @property
    def placed(self) -> bool:
        """Some part of the launch is fixed rather than drawn"""
        return self.station is not None or bool(self.launch) or self.launch_hours is not None or bool(self.launch_utc)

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
"""Each task's default time step: station keeping BLE's 3 min (at 3 h a move carries the balloon about twice the
50 km radius, DESIGN 54), the others the sweeps' 3 h. Any task takes any step in STEP_RANGE: 60 min runs all four"""
STEP_RANGE = {"station_keeping": (1.0, 60.0), "reach": (30.0, 360.0), "max_distance": (30.0, 360.0), "waypoints": (30.0, 360.0)}
"""Station keeping past an hour moves the balloon about the radius in a step; the fleet tasks below 30 min make
the GP belief condition on hundreds of readings a step"""
EPISODE_HOURS = {"station_keeping": 48.0, "reach": 150.0, "max_distance": 150.0, "waypoints": 150.0}
STATION_REPLAN_MINUTES = 72.0  # Pasetsky et al.'s replanning interval
FLEET_HORIZON_HOURS = FLEET_HORIZON * 3.0  # 60 h


def make_task(name: str, n_balloons: int = 1, sigma_ms: float | None = None, starts: str = "spread",
              step_minutes: float | None = None, sharing: str = "shared", planning: str = "joint", physics: str = "kinematic",
              day_of_year: float = 181.0, station=None, launch=(), launch_hours: float | None = None, launch_utc: str = "",
              record_utc: str = "", **task_overrides) -> Task:
    """A benchmark task. `sigma_ms` is the forecast error's size (default FORECAST_SIGMA_MS): the error drawn on the
    fleet tasks, and the scale of the belief's correction on station keeping.
    `starts` is "spread" (each launch at its own time in the record) or "zero" (all at the record's first hour,
    as the sweeps). `step_minutes` is the time between actions (default STEP_MINUTES): the episode keeps its
    length in hours, the climb cap its rate in km per hour, and the reference MPC its horizon and replanning
    interval in hours, so only the control rate changes. Any simulator TaskConfig field can be overridden, e.g.
    distance_km=1000 or n_moves=80. Station keeping with n_balloons > 1 is fleet coverage: the station counts
    as held while any balloon is within the radius (the simulator's fleet station objective). A fleet's `sharing`
    ("shared": one cooperative belief from every balloon's readings; "own": each balloon's readings only) and
    `planning` ("joint" or "own", the reference MPC's) are balloongym.cooperation's. `physics="ble"` flies BLE's
    balloon (balloongym.physics) in place of the kinematic one, with the sun at `day_of_year` at the record's start."""
    if sharing not in ("shared", "own") or planning not in ("joint", "own"):
        raise ValueError("sharing is 'shared' or 'own'; planning is 'joint' or 'own'")
    if physics not in ("kinematic", "ble"):
        raise ValueError("physics is 'kinematic' or 'ble'")
    modes = {"sharing": sharing, "planning": planning, "physics": physics, "day_of_year": float(day_of_year),
             **_placement(name, n_balloons, station, launch, launch_hours, launch_utc, record_utc)}
    if name not in TASKS:
        raise ValueError(f"task {name!r} is not one of {TASKS}")
    if starts not in ("spread", "zero"):
        raise ValueError("starts is 'spread' or 'zero'")
    if n_balloons < 1:
        raise ValueError("n_balloons is at least 1")
    minutes = STEP_MINUTES[name] if step_minutes is None else float(step_minutes)
    lo, hi = STEP_RANGE[name]
    if not lo <= minutes <= hi:
        raise ValueError(f"{name} takes a step of {lo:g} to {hi:g} minutes, not {minutes:g}")
    moves = EPISODE_HOURS[name] * 60.0 / minutes
    if abs(moves - round(moves)) > 1e-6:
        raise ValueError(f"a {minutes:g} min step does not divide the {EPISODE_HOURS[name]:g} h episode")
    moves, hours = round(moves), minutes / 60.0
    belief = dataclasses.replace(BeliefConfig(), sigma=FORECAST_SIGMA_MS if sigma_ms is None else float(sigma_ms))
    if name == "station_keeping":
        balloon, planner, task = fidelity.configs(fidelity.Cell("mpc", 0, "truth", 0.0, 1.0, fidelity.BASE_HORIZON_HOURS, "base"))
        if minutes != STEP_MINUTES[name]:
            balloon = dataclasses.replace(balloon, step_hours=hours, climb_cap_km=balloon.climb_cap_km * hours / balloon.step_hours)
            planner = dataclasses.replace(planner, horizon=round(fidelity.BASE_HORIZON_HOURS / hours),
                                          replan_every=max(1, round(STATION_REPLAN_MINUTES / minutes)))
            task = dataclasses.replace(task, n_moves=moves)
        task = dataclasses.replace(task, n_agents=n_balloons)
        return Task(name, "station", dataclasses.replace(task, **task_overrides), balloon, planner, belief, starts,
                    **modes)
    balloon, task = BalloonConfig(), TaskConfig(objective=OBJECTIVE[name], n_agents=n_balloons)
    planner = PlannerConfig(horizon=FLEET_HORIZON)
    if minutes != STEP_MINUTES[name]:
        balloon = dataclasses.replace(balloon, step_hours=hours, climb_cap_km=balloon.climb_cap_km * hours / balloon.step_hours)
        planner = dataclasses.replace(planner, horizon=round(FLEET_HORIZON_HOURS / hours), replan_every=max(1, round(180.0 / minutes)))
        task = dataclasses.replace(task, n_moves=moves)
    return Task(name, OBJECTIVE[name], dataclasses.replace(task, **task_overrides), balloon, planner, belief, starts,
                **modes)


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
