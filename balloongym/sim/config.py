"""One frozen dataclass of settings per piece of the simulator"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BalloonConfig:
    step_hours: float = 3.0  # one move
    substeps: int = 1  # Euler pieces per move
    climb_cap_km: float = 1.1  # the most the balloon can climb or sink in one move


@dataclass(frozen=True)
class PlannerConfig:
    horizon: int = 20  # moves planned ahead
    cost: Literal["summed", "final"] = "summed"  # what the planner minimises; fleet.plan supports "summed"
    candidates: int = 100  # random plans in the pool, beside the previous plan and small random climbs
    descend_top: int = 1  # how many of the best candidates are refined
    perturbation: float = 0.2  # half-width of the small random climbs, as a fraction of the cap
    optimizer: Literal["lbfgs", "normalised"] = "lbfgs"  # how the best candidates are refined
    iterations: int = 100  # refinement steps, at most
    step_size: float = 1.0  # normalised gradient descent's step
    tolerance: float = 1e-7  # stop refining once the gradient is this small
    replan_every: int = 1  # moves between solves; in between, the controller flies on along its last plan


@dataclass(frozen=True)
class BeliefConfig:
    """The Gaussian-process kernel of the synthetic forecast errors and of the wind estimate on the reach tasks:
    Matern 5/2 in place and altitude, Matern 3/2 in time. Fitted by scripts/fit_kernel.py to the error of a day-old
    forecast in July 2021 ERA5 between 20N and 50N"""

    sigma: float = 3.2  # m/s per wind component: the size of the forecast's error
    horizontal_km: float = 544.0  # length scale between places
    altitude_km: float = 1.3  # length scale between altitudes
    hours: float = 9.1  # time scale
    n_features: int = 256  # random Fourier features per draw: more is closer to the exact kernel, but slower
    reading_noise: float = 0.01  # m/s a reading is assumed off by, which keeps the solve well conditioned


@dataclass(frozen=True)
class TaskConfig:
    """Where an episode starts, and what it is for"""

    mode: Literal["random", "fixed"] = "random"
    objective: Literal["reach", "escape", "station", "targets"] = "reach"  # sim.fleet documents each
    n_agents: int = 1  # balloons flown together, sharing one wind estimate and planned jointly
    spread_km: float = 150.0  # a fleet's launch: balloon 0 on the drawn start, the rest evenly on a ring this far from it
    n_targets: int = 3  # stops in the targets objective, chained downwind from the start, distance_km / n_targets apart
    n_moves: int = 50  # length of an episode
    arrival_km: float = 200.0
    """Radius of the goal, the station or a target. On the reach objective the episode ends the first time the balloon
    is this close and later moves cost nothing; 0 turns that rule off"""

    start_hours: float = 0.0  # when in the record the episode starts
    # random mode: a start drawn inside the allowed area, the goal distance_km away
    distance_km: float = 2000.0
    direction: Literal["random", "downwind", "crosswind", "upwind"] = "downwind"
    """Where the goal is put relative to the flow at the start: with it, against it, a quarter turn off it (the side
    drawn per try), or at any bearing"""
    margin_deg: float = 3.0  # start and goal at least this far inside a regional record's edges
    lat_band: tuple[float, float] = (20.0, 50.0)  # launches and goals within these latitudes
    # fixed mode: these exact coordinates
    start_lat: float | None = None
    start_lon: float | None = None
    goal_lat: float | None = None
    goal_lon: float | None = None


@dataclass(frozen=True)
class RLConfig:
    """PPO's training settings (sim.rl, train.train_fleet)"""

    hidden: int = 64  # units in each of the two hidden layers, policy and value alike
    iterations: int = 2000  # PPO iterations, each collecting `envs` episodes
    envs: int = 32  # episodes per iteration, flown in parallel
    epochs: int = 4  # passes over each iteration's data
    minibatches: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 1e-3
    max_grad_norm: float = 0.5
    init_log_std: float = -0.5  # the policy's starting spread, in the pre-squash action
    reward_km: float = 1000.0  # the reward is minus the move's cost in these units
    train_seeds: int = 256  # launches training draws from
    seed_offset: int = 100_000  # training seeds start here, apart from every evaluation seed
