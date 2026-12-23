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

**Explicit launches.** By default every launch is drawn from its seed. Any part can be fixed instead, and the rest
is still drawn as by default. Station keeping (`make_task`): `station=(lat, lon)`, `launch=(lat, lon, altitude_km)`
(one per balloon for a fleet), and the start as `launch_hours` on the record's hour axis or `launch_utc` with
`record_utc`, the record's hour 0 (`balloongym.launches.hour_zero` gives it for a month or a record that stores its
`start_time`). The fleet tasks' settings (`centre`, `formation`, `launch`, `sites`, `windows`, ...) are in
[MISSIONS.md](MISSIONS.md). Each setting is checked against the wind: inside the record, within the altitude band,
24 h of history before the start and the episode plus 12 h after it. Longitudes are read modulo 360.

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

## Getting the weather records on a clean machine

There are two kinds of record, built by different scripts. Neither is bundled, and no public download is set up
yet (`records.HUB` is empty).

**The split records** (`test2022`, `valid2021`: what `evaluate_split` and the paper's scores fly). `scripts/transfer_records.py`
cuts them from a HEALPix ERA5 cache (nside 64, one `<YYYY-MM>.band.npy` and `<YYYY-MM>.times.npy` per month, as
cBottle's ERA5 is stored). It needs `numpy` and `healpy`. It writes `era5_val/` and `era5_test_coarse/` with a
`manifest.json` each, and checks every file before it writes the manifest:

```bash
pip install healpy
python scripts/transfer_records.py --bands /path/to/era5_healpix_cache --out records      # era5_train, era5_val, era5_test_coarse
python scripts/transfer_records.py --bands /path/to/era5_healpix_cache --out records --split era5_test_coarse
```

On a machine without that cache, the split records cannot be rebuilt from this repository yet: no script builds
the 1°, 6-hourly windows from a public ERA5 source. Copy them from a machine that has them. Every scored run's
provenance (below) stores each record's sha256, so two machines can check that they fly the same bytes.

**Monthly records** (the Gymnasium `wind="train"`, `"test"`, `"season"`, any `"YYYY-MM"`, and the earlier pipeline).
`scripts/make_record.py` downloads ERA5 anonymously from Google's public ARCO store and writes two records per month
into `$BALLOONGYM_RECORDS` (else `~/balloon-records`): `era5_tropics_<YYYY-MM>_l18_1h.npz` (station keeping: 2°,
30S to 30N, 18 levels, hourly) and `era5_global_<YYYY-MM>_l6_3h.npz` (2°, 80S to 80N, 6 levels, 3-hourly). It
needs internet and takes a bit over an hour a month. It resumes from `<records>/parts/<month>/`.

```bash
pip install -e ".[records]"                       # xarray, zarr, gcsfs
python scripts/make_record.py --month 2021-07     # or a range 2020-06:2020-08, a comma list, a split, or all
python scripts/make_record.py --check             # lists every record the splits need; exit 1 if any is missing
```

With the hub extra (`pip install -e ".[hub]"`) and `$BALLOONGYM_HUB` set to a Hugging Face dataset that holds them,
a missing monthly record is downloaded on first use (`records.fetch`). Split records are never downloaded:
`splits.record_path` only reads `records=`.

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
(below): `env.reset(options={"launch": seed})` flies any benchmark launch.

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

## Configurations and provenance

Every mission has one configuration object, its settings in five categories: **mission** (objective, duration,
scoring geometry, sites and windows), **balloon and fleet** (dynamics, limits, count, formation), **environment**
(launch place and time, weather source), **information** (forecast, sensing, what the belief keeps and shares) and
**controller** (decision interval, memory, action form). Evaluation (split, seeds, metric) applies across them.

```python
ref = bg.reference("area_coverage")             # the reference configuration, version config.REFERENCE_VERSION
two = bg.config("area_coverage", n_balloons=2)  # a custom copy; or ref.replace(balloon={"n_balloons": 2})
two.label                                       # "custom" (ref.label is "reference")
two.diff(ref)                                   # {"balloon.n_balloons": (2, 4)}
two.build()                                     # the Mission bg.task("area_coverage", n_balloons=2) gives
two.resolve()                                   # every setting, plain values; two.save("two.json"), bg.Config.load("two.json")
out = bg.evaluate_config(two, "steer", records="records/era5_test_coarse", out="steer.json")
```

The reference configurations are the paper's: station keeping with one balloon starting on station, 48 h, a
decision every 3 min, scored by TWR50; area coverage with four balloons on a 250 km ring, a 500 km region and
100 km footprints, 48 h, hourly decisions; targeted observation with the same fleet, 8 sites each open 6 h in
every 12 h, seen within 50 km. All are scored on the 384 `test2022` launches (the 128 `valid2021` launches are also
reference). Any changed condition labels a configuration custom, including a subset of launches, another metric,
another decision interval or weather that is not the split's records. Settings of a reference controller alone (the
steering rule's horizon, the reference MPC's planning) show in `diff` but leave the label alone.

A run's provenance is its resolved configuration and label, each record's sha256, the seeds, every launch's
coordinates and start (record hour and UTC), the controller's name, version and params hash, and every per-launch
score. `bg.evaluate_config` returns it. `bg.evaluate` and `bg.evaluate_split` write it when given `out=` (and
`controller_version=`). Their return values are unchanged. `bg.Config.load` reads the configuration back from a
provenance file to replay the run.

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
env = gym.make("BalloonGym/StationKeeping-v0", wind="synthetic")   # or AreaCoverage-v0, TargetedObservation-v0
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())   # info["score"]: the score so far
obs, info = env.reset(options={"launch": 7})      # launch seed 7, flown exactly as bg.evaluate flies it
```

| environment | observation (18 levels) | action | one step | training reward | evaluation score | end | memory at reset |
|---|---|---|---|---|---|---|---|
| `StationKeeping-v0` | (112,) float32, dimensionless features scaled to about [-1, 1] (`bg.station_features`); (115,) with `physics="ble"` | `Discrete(3)`: 0 up, 1 stay, 2 down, at 1.1 km per 3 h | 3 min | BLE's shaped reward: 1 within 50 km, else 0.4 · 2^(-(d - 50 km) / 100 km) | TWR50, the fraction of steps ending within 50 km (`info["score"]`) | truncated after 960 steps (48 h); with `physics="ble"`, terminated if the balloon fails | the belief's 48 readings (one every 18 min) are cleared |
| `AreaCoverage-v0` | (4, 69) float32, one row per balloon (`missions.make_env`); offsets per 500 km, winds per 20 m/s | `Box(-1, 1, (4,))`: each balloon's climb as a fraction of 1.1 km per 3 h | 60 min (twenty 3 min flight steps) | the hour's increment of coverage | coverage, the time-mean share of the region covered; the return equals it | truncated after 48 steps | the fleet's shared buffer of 48 readings is cleared |
| `TargetedObservation-v0` | (4, 115) float32, as area coverage plus 6 features per site | as area coverage | 60 min | the hour's increment of visit_fraction | visit_fraction, the share of (site, open window) slots seen; the return equals it | truncated after 48 steps | as area coverage |
| `StationKeepingFleet-v0` | (4, 114) | `MultiDiscrete([3] * 4)` | 3 min | BLE's reward for the balloon nearest the station | the fraction of steps with some balloon within 50 km | truncated after 960 steps | one shared buffer, 48 readings per balloon |
| `Reach-v0`, `MaxDistance-v0`, `Waypoints-v0` (on hold; `Fleet-v0` of four) | (47,), or (4, 47) | `Box(-1, 1, (n,))` of the climb cap per move, or `action="discrete"` | 3 h | minus the move's objective cost / 1,000 km | the task's cost in km (`info["cost_km"]`) | truncated after 50 moves; terminated when the objective is met | the GP belief's readings are cleared |

The training reward is not always the evaluation score. Station keeping trains on BLE's shaped reward and is scored
on TWR50. The fleet missions' reward is the score's own increment, so an episode's return is the headline. In every
environment `reset()` starts a fresh belief, so a controller's memory is one episode long. A policy that keeps
state across steps resets it with the episode. The fleet missions' environments take any setting of their
configuration (`gym.make("BalloonGym/AreaCoverage-v0", n_balloons=2)`, or `config=` a saved one), and `wind=`
"synthetic" (default), a record path, a `Wind`, or a month. `mission_env.py`'s docstring lists the rest.

`gym.make_vec(..., vectorization_mode="vector_entry_point")` steps a batch of station keeping or on-hold episodes in
one JAX call. `balloongym.env` (`StationEnv`, `FleetEnv`) and `missions.make_env` are the same environments as pure
JAX functions, for `jit` and `vmap`. `gym_env.py`'s docstring lists the keyword arguments.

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
  __init__.py   task, config, reference, evaluate, evaluate_split, evaluate_config, summary, the wind functions
  config.py     one configuration per mission in five categories: reference, replace, build, save/load, diff, label
  provenance.py what every scored run records: configuration, label, record hashes, seeds, launches, controller
  tasks.py      station keeping (and the on-hold tasks) as the simulator's settings; FORECAST_SIGMA_MS
  missions.py   area coverage and targeted observation: launches, drift, steer, scores, JAX environment
  splits.py     the test and validation launches
  benchmark.py  every controller flown on the same launches and scored
  train.py      QR-DQN (SETUP_C, train_transfer) and fleet PPO (train_fleet)
  wind.py       records, from_arrays, save, persistence, the synthetic field
  env.py        station keeping as pure JAX (StationEnv) and the on-hold tasks (FleetEnv)
  gym_env.py    the Gymnasium wrapper (station keeping, on-hold tasks)
  mission_env.py  the Gymnasium wrapper of the fleet missions (AreaCoverage-v0, TargetedObservation-v0)
  sim/          the simulator, copied unchanged from balloon_sim
examples/       quickstart, my_wind, my_task
scripts/        the paper's experiment runners (transfer_*.py)
tests/          tests/sim is the simulator's own suite; golden.json pins scores the code must keep
```
