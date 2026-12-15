# balloongym

Stratospheric balloon control as reinforcement-learning environments. A balloon can't steer. It can only change
altitude, and the wind at each altitude blows a different way. The controller gets a forecast of that wind,
which is wrong the way real forecasts are, and corrects it with what the balloon measures. The balloon flies in
the true wind.

balloongym is the project's simulator (`balloongym/sim`, a snapshot of `balloon_sim`) with a Gymnasium API, a
JAX API and a benchmark on top. Every environment step, controller, belief and trainer is the simulator's own
code.

## Tasks

| ID | task | step | score |
|---|---|---|---|
| `BalloonGym/StationKeeping-v0` | stay within 50 km of a point for 2 days | 3 min, up/stay/down | time within 50 km (TWR50) |
| `BalloonGym/Reach-v0` | get within 200 km of a goal 2,000 km downwind, and soon | 3 h, climb in [-1, 1] | summed distance to the goal (km) |
| `BalloonGym/MaxDistance-v0` | get as far from launch as possible | 3 h | summed distance from launch (km) |
| `BalloonGym/Waypoints-v0` | visit three points in a 2,000 km downwind chain | 3 h | summed distance to unvisited points (km) |

Each has a `Fleet-v0` version (`StationKeepingFleet-v0`, `ReachFleet-v0`, ...) with four balloons sharing one
belief and one reward. Fleet station keeping is coverage: the station is held while any balloon is within 50 km.

Every task takes `step_minutes`, the time between actions. The defaults are 3 min for station keeping and 3 h for
the others; 30 or 60 min works for all four. The episode, climb rate and reference MPC keep their lengths in hours.

Station keeping is in BLE's form: Pasetsky et al.'s control setup, and BLE's observation, reward and agent
(DESIGN 54, 57). The other three are the sweep's fleet objectives: 50 moves of 3 h, launches between 20N and
50N (DESIGN 45, 47, 48).

## Install

```bash
pip install -e ".[dev]"      # from this folder; add ",hub" to download the ERA5 records, ",records" to build any month, ",gpu" for CUDA, ",nvidia" for cBottle files
pytest                       # balloongym's tests, then the simulator's own (tests/sim)
```

## Gymnasium

```python
import gymnasium as gym
import balloongym  # registers the environments

env = gym.make("BalloonGym/Reach-v0")
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
print(info)  # {"cost_km": ..., "score": ...}
```

`examples/quickstart.py` flies each task and saves a picture of each.

For many episodes at once, a vector environment steps the whole batch in one JAX call:

```python
envs = gym.make_vec("BalloonGym/Reach-v0", num_envs=256, vectorization_mode="vector_entry_point", wind="train")
obs, info = envs.reset(seed=0)                                    # (256, obs_size)
obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
```

| argument | default | |
|---|---|---|
| `wind` | `"synthetic"` | a split (`"train"`, `"test"`, `"season"`, or `"sweep"`), any month (`"2021-03"`), a range or list of months (`"2020-06:2020-08"`, `"2020-07,2021-07"`, flown in turn), a path to an ERA5 `.npz` record, or a `balloongym.Wind` |
| `step_minutes` | the task's | time between actions: 1 to 60 for station keeping, 30 to 360 for the others |
| `n_balloons` | `1` | a fleet sharing one belief and reward (station keeping: coverage) |
| `sigma_ms` | `3.2` | the forecast error's size on the fleet tasks, m/s per component (3.2 is a day-old forecast) |
| `learns` | `True` | whether the belief takes the balloons' readings |
| `view` | `"column"` | what of the field the fleet observation shows: `"column"`, `"patch"` or `"ahead"` (DESIGN 52) |
| `action` | `"continuous"` | fleet tasks: a climb in [-1, 1] of the cap, or `"discrete"` (0 up, 1 stay, 2 down) |
| `launches` | `256` | training launches `reset()` draws from (seeds 100,000 up) |
| `test` | `False` | draw from the 32 test launches instead |
| `starts` | `"spread"` | each launch at its own time in the record; `"zero"`: all at hour 0, as the sweeps |
| `task_kwargs` | | any simulator `TaskConfig` field, e.g. `{"distance_km": 1000, "n_moves": 30}` |

## The forecast and the belief

The forecast is what the controller is told the wind is. The belief is the forecast corrected by what the
balloons measure.

**Fleet tasks.**
- The forecast is the truth minus a smooth random error. The error is a Gaussian process with the kernel
  fitted to a day-old forecast's error on ERA5: 544 km across, 1.3 km in altitude, 9.1 h in time.
- Every move, each balloon reads the true wind where it is. The belief is the GP posterior mean given every
  reading so far:

  `belief(x) = forecast(x) + k(x, X) K^-1 (reading(X) - forecast(X))`

  Near a reading, in place, altitude and time, the belief is close to the truth. The correction fades over the
  kernel's lengths.
- The observation gives the belief's wind at every level of the balloon's column. A reading says little about
  levels more than a kilometre or two from where it was taken, so a correction mostly helps the levels close
  to the balloon.
- `learns=False` sets the readings aside, and the belief is the raw forecast.

**Station keeping.**
- The forecast is persistence: the wind 24 h earlier (the record's own, or built by `wind.persistence`).
- The correction uses the kernel measured on eight weeks of real forecast error (DESIGN 57). It reaches about
  twice as far sideways as the fitted one and has its own altitude structure.
- The belief uses the latest 48 readings, one every 18 min.
- The observation gives each level's corrected mean, as BLE's features, and its uncertainty.

## Controllers and scoring

```python
from balloongym import benchmark, make_task, synthetic

task, wind = make_task("reach"), synthetic()
coast = benchmark.evaluate(task, wind, "coast")       # the 32 test launches
mpc = benchmark.evaluate(task, wind, "mpc")
benchmark.normalized(mpc, coast, mpc)                 # 0 = coast, 1 = MPC
benchmark.summary(mpc["value"])                       # mean, IQM, 95% bootstrap interval
```

Every controller is flown by the simulator's `fleet.fly` on the sweeps' test seeds and keys. Launch, forecast
error and flight are the same for every controller, and results compare with the sweep results.

| controller | |
|---|---|
| `coast` | never changes altitude (the floor) |
| `fixed_plan` | plans the whole flight once on the forecast, then flies it blind |
| `greedy` | the same MPC looking only 3 h ahead |
| `mpc` | the sweep's MPC (Myles's planner): replans on the belief, the forecast corrected by readings |
| `mpc_blind` | the same, readings set aside |
| `mpc_truth` | the same planner on the true wind |
| `hindsight` | knows the true wind, plans the whole remaining flight every move (the ceiling; fleet tasks) |
| `ppo` | a trained PPO policy (`train_ppo`) |
| `qrdqn` | a trained QR-DQN policy (`train_qrdqn`, station keeping) |

`value` is what the benchmark ranks on, higher better: TWR50 for station keeping, minus the summed cost (km)
for the fleet tasks.

## Wind records and splits

**Downloaded on first use.** The split months' records are published as a Hugging Face dataset: with the hub extra
(`pip install -e ".[hub]"`), a missing record is downloaded into `$BALLOONGYM_RECORDS` the first time it is
named, at a pinned revision (`balloongym.records.HUB`, `HUB_REVISION`; override with `$BALLOONGYM_HUB`,
`$BALLOONGYM_HUB_REVISION`). A month the hub does not hold is built from public ERA5 instead (below).
`scripts/upload_records.py` publishes records to a dataset.

**Your own months.** Train and test on whatever months you like: build them, then name them.

```bash
python scripts/make_record.py --month 2020-06:2020-08     # a record per month (about an hour each)
```

```python
train = gym.make("BalloonGym/Reach-v0", wind="2020-06:2020-08")        # three months, flown in turn
test = gym.make("BalloonGym/Reach-v0", wind="2022-07", test=True)       # any single month
```

`scripts/make_record.py --month 2021-07` builds a month of ERA5 (model levels 49 to 66, from Google's public
ARCO copy) into `$BALLOONGYM_RECORDS`: a tropical record for station keeping and a global one for the fleet tasks.
The benchmark's splits are months (`balloongym.records.PERIODS`): train July 2021, test July 2022, season January
2022. Every launch starts at its own time in the month, fixed by its seed, so every controller flies the same
launch at the same time.

```bash
python scripts/evaluate.py --task reach --controller mpc --split test --seeds 0-31
```

## Running the whole benchmark

`balloongym/protocol.py` lists every run: the reference controllers on every test launch, PPO and QR-DQN over 5
seeds, and the settings (control, season, forecast shift, fleet, BLE physics), plus every reference controller in every month × fleet × balloon combination, at a smaller forecast error, and at 30 and 60 min steps (`protocol.REFERENCE_SETTINGS`). `scripts/submit.py` sends it to Slurm, and
`scripts/summarise.py` turns the rows into tables. On Unicorn, follow `UNICORN.md`. On a laptop, the whole pipeline
runs small on synthetic wind:

```bash
python scripts/submit.py --smoke --wind synthetic --local --settings control
```

## Training

```bash
python scripts/train_ppo.py --task reach --out policies/reach.pkl
python scripts/evaluate.py --task reach --controller ppo --params policies/reach.pkl

python scripts/train_qrdqn.py --out runs/qrdqn/seed0
python scripts/evaluate.py --task station_keeping --controller qrdqn --params runs/qrdqn/seed0/params_best.npz
```

- **PPO** is `sim/rl.py`: one policy shared by every balloon, PPO's usual settings (`RLConfig`), untuned.
- **QR-DQN** is `sim/qrdqn.py`, BLE's published recipe (`QRConfig`).
- Both train on launches from seed 100,000 up, never the test seeds. QR-DQN keeps the weights that do best on
  validation launches (seed 200,000 up).

## JAX

```python
import jax
from balloongym import FleetEnv, make_task, synthetic, missions_for

wind, task = synthetic(), make_task("reach", n_balloons=4)
env = FleetEnv(task)
launches = missions_for(task, wind, range(100_000, 100_256))
obs, state = env.reset(wind.truth, launches, jax.random.key(0))
obs, state, reward, terminated, truncated, info = env.step(wind.truth, state, action)  # action (4,) in [-1, 1]
```

`reset` and `step` are pure and jitted, so `jax.vmap` runs many episodes at once. `StationEnv` is the same for
station keeping.

## Wind

`balloongym.load(path)` reads the project's ERA5 records: an `.npz` with `u`, `v` of shape
(time, altitude, lat, lon) and `hours`, `altitude_km`, `latitude`, `longitude`, plus `forecast_u` and
`forecast_v` if the record carries its persistence forecast.

`balloongym.synthetic()` is a global field for tests and getting started. It has winds that turn with
altitude, but it is not a model of real weather.

**Any wind, for training or testing.** `wind=` takes a split, a record path, a `Wind`, a list of records (a
pool, flown in turn) or a wind source from `balloongym.sources`. A generative model plugs in through one
function, `sample(i)`, that returns chunk i of its weather as a `Wind` or as a record's arrays:

```python
from balloongym import sources

gen = sources.Generator(lambda i: my_model.generate(seed=i))     # chunk i+1 is made while chunk i flies
env = gym.make("BalloonGym/StationKeeping-v0", wind=gen, wind_every=64, kernel="fit")
envs = gym.make_vec("BalloonGym/Reach-v0", num_envs=256, vectorization_mode="vector_entry_point", wind=gen)
```

`wind_every` is how many episodes fly in one chunk before the next. Every chunk needs the same grid shape.

**Earth2Studio and PhysicsNeMo.** `balloongym.earth2` turns any Earth2Studio data source (`source(time,
variable) -> DataArray`: CBottle3D, ARCO_ERA5, GFS, ...) into such a generator, with no earth2studio import in
balloongym:

```python
from earth2studio.data import ARCO_ERA5, CBottle3D
from balloongym import earth2

gen = earth2.generator(ARCO_ERA5(), start=datetime(2022, 7, 1), chunk_hours=168, levels=earth2.MODEL_BAND)
cbottle = CBottle3D.load_model(CBottle3D.load_default_package(), seed=0).to("cuda")
gen = earth2.generator(cbottle, start=datetime(2010, 1, 1), chunk_hours=72, levels=earth2.CBOTTLE_LEVELS)
```

It warns when a source's frames are not related in time, as CBottle3D's are not (one independent sample per
timestamp).

**The belief's kernel.** `kernel="default"` uses the kernels fitted to ERA5; `kernel="fit"` fits the same
kernels to the chosen wind (`balloongym.kernels`, the repo's fitting scripts on a `Wind`), so the belief is
calibrated to that wind. The scripts take `--kernel fit` too.

**Random winds.** `wind="gp"`, `"gp_ble"` or `"simplex"` is a random wind (a mean shear plus one draw of our GP,
BLE's GP or BLE's simplex noise), the simplest environment: no download, seeded by `wind_seed`.
`sources.random_generator("simplex")` gives a new one every chunk.

**cBottle (PhysicsNeMo).** Earth2Studio's CBottleVideo, the temporally coherent cBottle sampled with PhysicsNeMo's
diffusion solvers, is a wind source directly, as is any Earth2Studio prognostic model:

```python
from earth2studio.models.px import CBottleVideo
video = CBottleVideo.load_model(CBottleVideo.load_default_package()).to("cuda")
gen = earth2.prognostic_generator(video, datetime(2010, 7, 1), chunk_hours=168, levels=earth2.CBOTTLE_LEVELS)
```

Files written by cBottle's own video inference script fly too:

```python
from balloongym import cbottle
env = gym.make("BalloonGym/Reach-v0", wind=cbottle.pool("runs/cbottle/*.nc"), wind_every=64)
```

## Cooperation

A fleet's belief is cooperative by default: every balloon's readings correct every balloon's belief. `sharing="own"`
gives each balloon its own readings only:

```python
gym.make("BalloonGym/StationKeepingFleet-v0", sharing="own")
```

The reference MPC also plans the fleet jointly or each balloon alone (`make_task(..., planning="own")`,
`evaluate.py --sharing own --planning own`); all four combinations are in the fleet setting.

## Balloon physics

`physics="ble"` replaces the kinematic balloon with BLE's superpressure balloon (`balloongym.physics`): it rises by
venting air and sinks by pumping air in with a solar-charged compressor, and BLE's safety layers can override it. It
flies every task and every controller; observations gain battery, superpressure and day or night.

```python
gym.make("BalloonGym/StationKeeping-v0", wind="test", physics="ble")
```

## Layout

```
balloongym/
  sim/          the simulator, copied unchanged from balloon_sim at b50295b (see sim/__init__.py)
  tasks.py      the four tasks, each a fixed set of the simulator's settings
  wind.py       records, persistence forecasts, the synthetic field
  sources.py    where the wind comes from: one wind, a pool of records, a generator
  earth2.py     an Earth2Studio data source (cBottle, ARCO ERA5, ...) as a generator
  kernels.py    the belief's kernel fitted to any wind
  cbottle.py    cBottle-video's NetCDF as wind; healpix.py puts HEALPix on the grid
  cooperation.py  a fleet with or without the cooperative belief, planned jointly or alone
  physics.py    BLE's balloon (physics="ble")
  env.py        FleetEnv and StationEnv: reset and step from the simulator's functions
  gym_env.py    the Gymnasium wrapper
  benchmark.py  every controller on the test launches, the normalized score, summaries
  train.py      PPO and QR-DQN
  render.py     a picture of an episode
scripts/        evaluate.py, train_ppo.py, train_qrdqn.py
tests/          balloongym's tests; tests/sim is the simulator's own suite
```

## Status

Version 0.2.

- The simulator, controllers and RL are the project's code.
- What's left:
  - The ERA5 records aren't bundled.
  - There are no baseline results on ERA5 yet.
  - BLE's balloon physics is an option and is not yet checked side by side against BLE itself.
