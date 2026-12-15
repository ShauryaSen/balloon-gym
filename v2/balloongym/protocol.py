"""The benchmark's runs, written down once: which controllers fly which tasks in which split, which policies are
trained, and what each job needs from Slurm. scripts/submit.py turns this into array jobs; nothing else decides
what runs.

Settings (docs/benchmark-paper-plan-2026-11-19.md), each changing one thing:

    control         every task, trained on the train month, scored on the test month (a year later, same season)
    season          the same policies and references, scored in the opposite season
    forecast_shift  PPO trained with a forecast error about BLE's size (SHIFT_SIGMA_MS) and scored with a day-old
                    forecast's (3.2 m/s): does a policy trained on an easy forecast hold up on a real one?
    fleet           every task with FLEET_SIZE balloons and one reward; station keeping as coverage (held while any
                    balloon is within 50 km). References with the cooperative belief and joint planning (the
                    simulator's fleet), and MPC in the other three cooperation modes (balloongym.cooperation): own
                    belief, own planning, or both, which splits what cooperating is worth into what pooling
                    readings gives and what planning together gives. PPO with the shared belief; QR-DQN is BLE's
                    one-balloon agent
    physics         every task with BLE's balloon (balloongym.physics: vent to rise, pump to sink, a solar battery and
                    BLE's safety layers) in place of the kinematic one, references only: how much the planner, which
                    plans with the kinematic model, loses to the real balloon's limits
    train           the references on the training month itself, references only: how far the test month's
                    numbers move from the month the policies learned on

References only, so every reference controller has a number in every combination (REFERENCE_SETTINGS):
fleet_season, fleet_train (the fleet in the other months), physics_season, physics_train, fleet_physics,
fleet_physics_season, fleet_physics_train (BLE's balloon, alone and in a fleet, in every month), small_error (the
forecast-shift setting's training forecast, fleet tasks), step30 and step60 (a 30 or 60 min action step).

Every reference controller flies every test launch as its own job (an MPC flight takes 10 s to minutes), so a
failure costs one row. A learned policy's evaluation is one job per policy, all its splits in it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TEST_SEEDS = 32  # launches 0 .. 31 (balloongym.env.TEST_SEEDS)
LEARNING_SEEDS = (0, 1, 2, 3, 4)
FLEET_TASKS = ("reach", "max_distance", "waypoints")
FLEET_SIZE = 4
DAY_OLD_SIGMA_MS = 3.2
SHIFT_SIGMA_MS = 0.64  # about BLE's noise at BLE's size: a fifth of a day-old forecast's error (fidelity results 2026-11-18)
REFERENCE_SETTINGS = {
    # setting: (split, balloons, BLE's balloon, more evaluate.py arguments, MPC in the other cooperation modes)
    "control": ("test", 1, False, {}, False),
    "season": ("season", 1, False, {}, False),
    "train": ("train", 1, False, {}, False),
    "fleet": ("test", FLEET_SIZE, False, {}, True),
    "fleet_season": ("season", FLEET_SIZE, False, {}, True),
    "fleet_train": ("train", FLEET_SIZE, False, {}, True),
    "physics": ("test", 1, True, {}, False),
    "physics_season": ("season", 1, True, {}, False),
    "physics_train": ("train", 1, True, {}, False),
    "fleet_physics": ("test", FLEET_SIZE, True, {}, False),
    "fleet_physics_season": ("season", FLEET_SIZE, True, {}, False),
    "fleet_physics_train": ("train", FLEET_SIZE, True, {}, False),
    "small_error": ("test", 1, False, {"--sigma": f"{SHIFT_SIGMA_MS:g}"}, False),
    "step30": ("test", 1, False, {"--step-minutes": "30"}, False),
    "step60": ("test", 1, False, {"--step-minutes": "60"}, False),
}
"""Where the reference controllers fly: every reference controller on every task, in each of these. small_error is
the forecast-shift setting's training forecast (fleet tasks only); step30 and step60 a coarser action step"""
SETTINGS = ("control", "season", "forecast_shift", *(s for s in REFERENCE_SETTINGS if s not in ("control", "season")))

REFERENCES = {
    "fleet": ("coast", "greedy", "fixed_plan", "mpc", "mpc_blind", "mpc_truth", "hindsight"),
    "station": ("coast", "greedy", "mpc", "mpc_blind", "mpc_truth"),  # no fixed plan or hindsight (decisions 53, 55)
}
COOPERATION_MODES = (("shared", "own"), ("own", "joint"), ("own", "own"))  # (sharing, planning) beyond the default
COOPERATION_REFERENCES = ("mpc",)

MINUTES = {"coast": 20, "greedy": 90, "mpc": 120, "mpc_blind": 120, "mpc_truth": 120, "fixed_plan": 120, "hindsight": 480}
"""Time limit of one reference flight, by controller (doubled for a fleet). Generous: a late job loses its row"""


@dataclass(frozen=True)
class Resources:
    cpus: int = 1
    mem_gb: int = 8
    minutes: int = 120
    gpu: bool = False


@dataclass(frozen=True)
class Job:
    phase: str  # "reference", "train" or "learned"
    name: str  # also the stem of what it writes
    args: tuple[str, ...]  # a script under scripts/ and its arguments
    resources: Resources = field(default_factory=Resources)

    def command(self, python: str) -> str:
        return " ".join([python, *self.args])


@dataclass(frozen=True)
class Run:
    """Where one submission writes: rows/ (one JSONL per job), policies/, logs/, jobs/, summary/"""

    root: str  # e.g. runs/2026-12-03
    wind: tuple[str, ...] = ()  # e.g. ("--wind", "synthetic") in place of --split, for a local smoke run
    small: bool = False  # a smoke run: 2 launches, a few training steps

    def where(self, split: str) -> tuple[str, ...]:
        return self.wind if self.wind else ("--split", split)


def _seeds(run: Run) -> range:
    return range(2) if run.small else range(TEST_SEEDS)


def policy_name(task: str, n: int, sigma: float | None, seed: int) -> str:
    tag = f"{task}" + (f"-n{n}" if n > 1 else "") + (f"-sigma{sigma:g}" if sigma is not None else "")
    return f"{'qrdqn' if task == 'station_keeping' else 'ppo'}-{tag}-seed{seed}"


def _policies(settings: tuple[str, ...]) -> list[tuple[str, int, float | None, tuple[tuple[str, str], ...]]]:
    """(task, balloons, training sigma, the (setting, split) evaluations) of every policy trained"""
    out = []
    splits = tuple((s, s if s != "control" else "test") for s in ("control", "season") if s in settings)
    if splits:
        out += [(task, 1, None, splits) for task in ("station_keeping", *FLEET_TASKS)]
    if "forecast_shift" in settings:
        out += [(task, 1, SHIFT_SIGMA_MS, (("forecast_shift", "test"),)) for task in FLEET_TASKS]
    if "fleet" in settings:
        out += [(task, FLEET_SIZE, None, (("fleet", "test"),)) for task in FLEET_TASKS]
    return out


def jobs(run: Run, settings: tuple[str, ...] = SETTINGS) -> list[Job]:
    unknown = set(settings) - set(SETTINGS)
    if unknown:
        raise ValueError(f"no setting {sorted(unknown)}; one of {SETTINGS}")
    rows, policies = f"{run.root}/rows", f"{run.root}/policies"
    out: list[Job] = []

    # the reference controllers, one launch a job
    flights = []
    for setting in settings:
        if setting not in REFERENCE_SETTINGS:
            continue
        split, n, physics, extra, cooperation = REFERENCE_SETTINGS[setting]
        for task in ("station_keeping", *FLEET_TASKS):
            if extra.get("--sigma") and task == "station_keeping":
                continue  # station keeping's forecast error is the record's own, not a setting
            flights += [(setting, split, task, n, c, ("shared", "joint")) for c in REFERENCES["station" if task == "station_keeping" else "fleet"]]
            if cooperation:
                flights += [(setting, split, task, n, c, mode) for c in COOPERATION_REFERENCES for mode in COOPERATION_MODES]
    for setting, split, task, n, controller, (sharing, planning) in flights:
        default = (sharing, planning) == ("shared", "joint")
        minutes = MINUTES[controller] * (2 if n > 1 else 1) * (1 if default else n)  # a mode off the default plans once per balloon
        step = float(REFERENCE_SETTINGS[setting][3].get("--step-minutes", 0))
        if step and task != "station_keeping":  # more moves than the fleet tasks' 3 h ones
            minutes *= max(1, round(180.0 / step))
        for seed in _seeds(run):
            mode = "" if default else f"-{sharing}-{planning}"
            name = f"ref-{setting}-{task}-n{n}-{controller}{mode}-seed{seed}"
            args = ("scripts/evaluate.py", "--task", task, "--controller", controller, "--n-balloons", str(n), *run.where(split),
                    "--seeds", str(seed), "--setting", setting, *(() if default else ("--sharing", sharing, "--planning", planning)),
                    *(("--physics", "ble") if REFERENCE_SETTINGS[setting][2] else ()),
                    *(a for kv in REFERENCE_SETTINGS[setting][3].items() for a in kv),
                    "--out", f"{rows}/{name}.jsonl")
            out.append(Job("reference", name, args, Resources(minutes=minutes)))

    # the learned policies: train[i] and learned[i] are the same policy, so evaluation i waits on training i
    for task, n, sigma, evaluations in _policies(settings):
        for seed in LEARNING_SEEDS[: 2 if run.small else None]:
            name = policy_name(task, n, sigma, seed)
            if task == "station_keeping":
                steps = ("--steps", "1000", "--eval-every", "500") if run.small else ()
                train = ("scripts/train_qrdqn.py", *run.where("train"), "--seed", str(seed), *steps, "--out", f"{policies}/{name}")
                params, controller = f"{policies}/{name}/params_best.npz", "qrdqn"
                use = Resources(cpus=4, mem_gb=32, minutes=1440, gpu=True)
            else:
                steps = ("--set", "iterations=2", "--set", "envs=4") if run.small else ()
                shift = ("--sigma", f"{sigma:g}") if sigma is not None else ()
                train = ("scripts/train_ppo.py", "--task", task, "--n-balloons", str(n), *shift, *run.where("train"),
                         "--seed", str(seed), *steps, "--out", f"{policies}/{name}.pkl")
                params, controller = f"{policies}/{name}.pkl", "ppo"
                use = Resources(cpus=4, mem_gb=32, minutes=1440, gpu=True)
            out.append(Job("train", name, train, use))
            evaluate = ["scripts/evaluate.py", "--task", task, "--controller", controller, "--n-balloons", str(n),
                        "--params", params, "--seeds", f"0-{len(_seeds(run)) - 1}", "--out", f"{rows}/{name}.jsonl"]
            for setting, split in evaluations:
                evaluate += ["--run", f"{setting}:{run.wind[1] if run.wind else split}"]
            out.append(Job("learned", name, tuple(evaluate), Resources(cpus=2, mem_gb=16, minutes=240)))
    return out
