# balloongym

A benchmark for controlling stratospheric balloons. A balloon can't steer. It can only change altitude, and the
wind at each altitude blows a different way. A controller gets a forecast of that wind, which is wrong the way real
forecasts are, and corrects it with what the balloons measure. The balloons fly in the true wind: historical ERA5
reanalysis, not real flights.

## Install

```bash
pip install -e ".[dev]"     # from this folder; add ",hub" to download the ERA5 records, ",records" to build any month, ",gpu" for CUDA, ",nvidia" for cBottle files
pytest -m fast              # the contributors' subset, under a minute
pytest                      # everything, about 12 minutes on a laptop CPU
```

## In 25 lines

```python
import jax.numpy as jnp
import balloongym as bg

task = bg.task("station_keeping")                 # or "area_coverage", "targeted_observation"
wind = bg.synthetic(hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)   # or bg.load("record.npz")

def toward_station(obs):                          # one observation -> bg.UP, bg.STAY or bg.DOWN
    angle = obs[7:].reshape(-1, 3)[:, 1]          # per level: 0 if its wind blows straight to the station
    best = jnp.argmin(angle) - angle.shape[0] // 2
    return jnp.where(best > 0, bg.UP, jnp.where(best < 0, bg.DOWN, bg.STAY))

for controller in ("drift", toward_station):      # the same launches for every controller
    res = bg.evaluate(task, wind, controller, seeds=range(8))
    print(controller, bg.summary(res["score"]))   # mean, IQM, 95% bootstrap interval

# the paper's test: 384 launches of 2022, scored exactly as the paper scores them
res = bg.evaluate_split(task, toward_station, "test2022", records="records/era5_test_coarse")
```

`examples/quickstart.py` runs this on all three tasks in a few seconds.

## Tasks

| task | the fleet | score (`res["score"]`, higher is better) |
|---|---|---|
| `station_keeping` | one balloon, an action every 3 min (up, stay, down), 48 h | fraction of time within 50 km of the station (TWR50) |
| `area_coverage` | four balloons launched on a 250 km ring inside a 500 km disk centred between 10S and 10N, a climb rate per balloon every hour, 48 h | the time-mean share of the disk under some balloon's 100 km footprint (25 km cells) |
| `targeted_observation` | the same fleet | the share of (site, open window) slots seen within 50 km: 8 sites, each open 6 h in every 12 h |

Station keeping is in BLE's form (Pasetsky et al.'s control setup; BLE's observation, reward and agent). The fleet
tasks' launches, controllers and environment are `balloongym.missions`; their settings are
`missions.PilotConfig` (`bg.task("area_coverage", n_balloons=2)`).

**The forecast and the belief.** The forecast is persistence: the true wind 24 h earlier. Every so often each
balloon reads the true wind where it is. The belief is the forecast corrected by the latest readings through a
Gaussian process with a kernel measured on real forecast error. The correction's scale is fixed at
`bg.tasks.FORECAST_SIGMA_MS` = 3.2 m/s for every task; it is never read from the wind being flown.

## The test and validation launches

`balloongym.splits` fixes them. Every controller and every task flies the same launches.

| split | windows | launches |
|---|---|---|
| `test2022` | 12 windows of ERA5 2022, one per month, each 240 h from 00 UTC on the 16th | 32 per window, seeds 32 (m - 1) + i in month m: **384** |
| `valid2021` | the same 12 windows in 2021 | **128**, seeds 200,000 to 200,127 split across the windows |

A launch is fixed by its seed and its window: start time, place, station or region, balloons, sites. Choose
checkpoints and settings on `valid2021` only; score `test2022` once. Training uses other years and seeds from
100,000 up.

Each window is one record file, `era5_tropics_<YYYY-MM>_l18_6h.npz`: 1°, 30S to 30N, all longitudes, 18 levels
(14.3 to 20.2 km), 6-hourly. `scripts/transfer_records.py` builds them from ERA5 (the records are not bundled);
`evaluate_split(..., records=folder)` reads them from `folder`.

## Your controller

A controller is a function of one observation that JAX can trace (`jax.numpy`, no Python `if` on values). The
benchmark flies it on the paper's flight.

- **Station keeping:** `obs` has 112 entries (18 levels); `bg.station_features(18)` names them. Return `bg.UP`,
  `bg.STAY` or `bg.DOWN`.
- **Fleet tasks:** `obs` is (balloons, features), one row per balloon (`missions.make_env` describes it; column 0 is
  altitude across the band, -1 to 1). Return a climb per balloon in [-1, 1] of the 1.1 km per 3 h rate.

Built-in controllers: `"drift"` (never changes altitude) on every task, `"steer"` (the hand-written hourly rule on
the uncorrected forecast) on the fleet tasks, `"mpc"` on station keeping. Trained policies: `"qrdqn"` with
`params=` and `qr_config=SETUP_C` (`balloongym.train`) on station keeping, `"ppo"` with `params=` on the fleet tasks.

A controller that keeps its own state, or Python code that JAX can't trace, flies the Gymnasium environment
(below) for station keeping: `env.reset(options={"launch": seed})` flies any benchmark launch.

## Your wind

Any wind is arrays in the record layout: `u`, `v` of shape (time, altitude, lat, lon) in m/s, and `hours`,
`altitude_km`, `latitude`, `longitude`. Optional `forecast_u`, `forecast_v` give the forecast; otherwise it is
persistence.

```python
wind = bg.from_arrays(my_model(seed=0))   # a dict of those arrays
bg.save("mine.npz", wind)                 # bg.load("mine.npz") reads it back unchanged
```

A regional box works as well as a global field. To train on new weather every few episodes, wrap the model as
`balloongym.sources.Generator(my_model)` and pass it as `wind=` to the Gymnasium environment.
`examples/my_wind.py` is a complete example.

## Your task

A fleet task is a score of the flown tracks. `missions.flights(task, wind, controller, seeds)` flies any
controller on the benchmark's launches and returns each launch and its flight (`lat`, `lon` of shape (samples,
balloons), `hours` after launch). Write `score(launch, flight) -> float`. `examples/my_task.py` adds "time in
region" in 15 lines. A task that needs its own observation or reward for learning adds a branch to
`missions.make_env`'s `observe` and `account`, as area coverage and targeted observation do.

## Training

```python
from balloongym.train import SETUP_C, FLEET_RL, train_transfer, train_fleet
```

- **Station keeping: QR-DQN**, BLE's recipe (`sim/qrdqn.py`). `train_transfer` is the paper's loop: one shuffled
  weather window at a time, the checkpoint chosen on a validation panel. `SETUP_C` is the paper's network (3
  layers of 256, learning rate 5e-5); `QRConfig()` is BLE's own (8 layers of 600). `scripts/transfer_train.py` runs it.
- **Fleet tasks: PPO** with one policy shared by the fleet. `train_fleet` trains it, the checkpoint chosen on a
  validation panel. `scripts/transfer_fleet_train.py` runs it.

## Gymnasium and JAX

```python
import gymnasium as gym
env = gym.make("BalloonGym/StationKeeping-v0", wind="synthetic")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())   # info["score"]: TWR50 so far
obs, info = env.reset(options={"launch": 7})      # launch seed 7, flown exactly as bg.evaluate flies it
```

`gym.make_vec(..., vectorization_mode="vector_entry_point")` steps a batch in one JAX call. `balloongym.env`
(`StationEnv`, `FleetEnv`) and `missions.make_env` are the same environments as pure JAX functions, for `jit` and
`vmap`. `gym_env.py`'s docstring lists the keyword arguments.

## Also in the package

These predate the benchmark's three tasks and stay for the earlier experiments:

- Tasks `reach`, `max_distance` and `waypoints` (on hold), with their sweep controllers (`coast`, `fixed_plan`,
  `greedy`, `mpc`, `mpc_blind`, `mpc_truth`, `hindsight`) and `train.train_ppo`. Gymnasium IDs `Reach-v0`,
  `MaxDistance-v0`, `Waypoints-v0` and a `Fleet-v0` of each.
- `balloongym.records`: monthly records (`scripts/make_record.py`, July 2021 train, July 2022 "test"). This July
  split and `scripts/evaluate.py` are the earlier pipeline; **the benchmark's test is `splits.TEST`.**
  The Gymnasium `wind=` also takes any month (`"2021-03"`) or a range or list of months (`"2020-06:2020-08"`,
  `"2020-07,2021-07"`, flown in turn); `scripts/make_record.py --month 2020-06:2020-08` builds them. With the hub
  extra, a missing split record is downloaded on first use into `$BALLOONGYM_RECORDS` from a Hugging Face dataset at
  a pinned revision (`records.HUB`, `HUB_REVISION`; override with `$BALLOONGYM_HUB`, `$BALLOONGYM_HUB_REVISION`);
  `scripts/upload_records.py` publishes records to a dataset.
- `balloongym/protocol.py` lists every run of that earlier pipeline: the reference controllers on every test launch,
  PPO and QR-DQN over 5 seeds, the settings (control, season, forecast shift, fleet, BLE physics) and every
  reference controller in every month × fleet × balloon combination, at a smaller forecast error, and at 30 and 60
  min steps (`protocol.REFERENCE_SETTINGS`). `scripts/submit.py` sends it to Slurm (requeued on preemption),
  `scripts/summarise.py` makes the tables, `scripts/figures.py` the figures; `ppo_tuned.json` is the PPO setting
  `scripts/tune_ppo.py` chose. On Unicorn, follow `UNICORN.md`.
- BLE's superpressure balloon (`physics="ble"`), fleets with their own beliefs (`balloongym.cooperation`),
  Earth2Studio and cBottle wind sources (`balloongym.earth2`, `balloongym.cbottle`), kernels fitted to any wind
  (`balloongym.kernels`).

## Layout

```
balloongym/
  __init__.py   task, evaluate, evaluate_split, summary, the wind functions
  tasks.py      station keeping (and the on-hold tasks) as the simulator's settings; FORECAST_SIGMA_MS
  missions.py   area coverage and targeted observation: launches, drift, steer, scores, JAX environment
  splits.py     the test and validation launches
  benchmark.py  every controller flown on the same launches and scored
  train.py      QR-DQN (SETUP_C, train_transfer) and fleet PPO (train_fleet)
  wind.py       records, from_arrays, save, persistence, the synthetic field
  env.py        station keeping as pure JAX (StationEnv) and the on-hold tasks (FleetEnv)
  gym_env.py    the Gymnasium wrapper
  sim/          the simulator, copied unchanged from balloon_sim
examples/       quickstart, my_wind, my_task
scripts/        the paper's experiment runners (transfer_*.py)
tests/          tests/sim is the simulator's own suite; golden.json pins scores the code must keep
```
