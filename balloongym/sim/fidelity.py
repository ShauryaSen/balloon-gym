"""The station-keeping setup the planner and the environment share: step, climb rate, horizon and launch band

The control setup follows Pasetsky, Lin, Guo and Dean (arXiv 2511.07761): 3 min steps, a 12 h horizon, a replan
every 72 min, a 2 day flight, and time within 50 km of the station as the score.
"""

from pathlib import Path
from typing import NamedTuple

from balloongym.sim.config import BalloonConfig, PlannerConfig, TaskConfig

STEP_HOURS = 0.05
CLIMB_KM_PER_3H = 1.1
BASE_HORIZON_HOURS = 12.0
GREEDY_HOURS = 3.0  # the horizon of the short-sighted planner
REPLAN_STEPS = 24
EPISODE_STEPS = 960
STATION_KM = 50.0
LAUNCH_BAND = (-10.0, 10.0)  # degrees of latitude

MEASURED_KERNEL = str(Path(__file__).parent / "data" / "measured-kernel-2026-11-18.json")
"""The forecast-error covariance fitted to eight weeks of ERA5 (belief.MeasuredKernel)"""


class Cell(NamedTuple):
    """The settings of one flight"""

    controller: str  # "mpc" or "coast"
    seed: int
    copy: str  # the wind the planner plans on, a degrade.copy name
    size: float  # that copy's error in m/s, for the names that take one
    climb_scale: float  # the climb limit as a multiple of CLIMB_KM_PER_3H
    horizon_hours: float
    arm: str  # a label


def split_copy(copy: str) -> tuple[str, float]:
    """A degrade.copy name and its error size: "simplex@2" is ("simplex", 2.0), "levels:3" is ("levels:3", 0.0)"""
    name, _, size = copy.partition("@")
    return name, float(size) if size else 0.0


def configs(cell: Cell) -> tuple[BalloonConfig, PlannerConfig, TaskConfig]:
    """The balloon, planner and task a flight uses"""
    balloon = BalloonConfig(step_hours=STEP_HOURS, substeps=1, climb_cap_km=CLIMB_KM_PER_3H * STEP_HOURS / 3.0 * cell.climb_scale)
    planner = PlannerConfig(horizon=int(round(cell.horizon_hours / STEP_HOURS)), replan_every=REPLAN_STEPS, candidates=100,
                            optimizer="normalised", iterations=100, step_size=1.0, tolerance=1e-7)
    task = TaskConfig(objective="station", n_agents=1, n_moves=EPISODE_STEPS, arrival_km=STATION_KM, lat_band=LAUNCH_BAND, distance_km=300.0)
    return balloon, planner, task
