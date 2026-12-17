# balloongym: design decisions

What was decided in building `v2/`, and why. The simulator underneath has its own decisions in the repo's
`DESIGN.md`, cited here as "DESIGN n". Tags: **(measured)** checked by running it; **(assumed)** a judgement,
unverified.

## 1. Structure

**1.1 A separate package in `v2/`.** `balloongym` has its own `pyproject.toml`, venv and tests, on branch
`benchmark-plan`.
- Why: the benchmark should be one installable thing others can use. Shaurya's experiments keep running in
  `balloon_sim/` without anything here getting in the way.

**1.2 The simulator is copied in, not imported.** `balloongym/sim/` is `balloon_sim/` at b50295b (2026-11-18).
Only the import path is changed (`balloon_sim` → `balloongym.sim`). His tests are copied into `tests/sim/`
the same way.
- Why: we reuse what is built and vetted (the dynamics, the forecast and belief, the fleet tasks, Myles's
  planner, MPC, PPO, QR-DQN), while later changes to `balloon_sim/` can't change our results.
- To take a later change: copy the module over, rerun both test suites.
- One edit in the copied tests: `tests/sim/test_results.py` points one level further up for `scripts/`.

**1.3 balloongym's own code only wires the simulator together.** It has no physics, forecast, task or planner
code of its own:

| module | what it does |
|---|---|
| `tasks.py` | named settings |
| `env.py` | reset and step from the simulator's functions |
| `gym_env.py` | the Gymnasium wrapper |
| `benchmark.py` | scoring |
| `train.py` | calls the trainers |
| `wind.py` | records and the synthetic field |
| `render.py` | pictures |

- v0.1 (b59cca1) had its own implementations of all of these. It was replaced so there is one simulator, not two.

**1.4 Ruff and formatting skip `sim/` and `tests/sim/`**, so the copy stays byte-identical to the source
apart from imports.

## 2. Tasks

**2.1 Two families, because the simulator has two control setups.**

| ID | simulator code | step | action | episode | launches |
|---|---|---|---|---|---|
| StationKeeping-v0 | `station_env` (DESIGN 54, 57) | 3 min | up / stay / down | 960 steps, 2 days | 10S–10N |
| Reach-v0 | `fleet` + `rl`, objective `reach` | 3 h | climb in [-1, 1] × 1.1 km | 50 moves, 6.25 days | 20N–50N |
| MaxDistance-v0 | objective `escape` | 3 h | same | same | same |
| Waypoints-v0 | objective `targets` | 3 h | same | same | same |

- Settings are the sweeps' own:
  - **Station keeping:** `fidelity.configs` for the base cell. That is Pasetsky et al.: a 12 h horizon,
    replanning every 72 min, the normalised optimizer, a 50 km radius.
  - **Fleet tasks:** `TaskConfig` defaults: 2,000 km downwind, a 200 km arrival radius, 3 waypoints, and the
    MPC horizon of 20 (ExperimentConfig.new_objective_horizon).
- **One time step option for every task** (`make_task(..., step_minutes=)`, `gym.make(..., step_minutes=)`,
  2026-12-04). Each task keeps its default (station keeping 3 min, the others 3 h), and any task takes any step
  in `tasks.STEP_RANGE`: station keeping 1 to 60 min, the others 30 to 360 min, so 30 or 60 min runs all four
  at one step. A change of step changes only the control rate. The episode keeps its hours (48 or 150), the
  climb cap its km per hour, the reference MPC its horizon (12 or 60 h) and replanning interval (72 min or 3 h)
  in hours, station keeping its reading every 18 min and the latest 14.4 h of them, and QR-DQN its discount per
  hour and its exploration phases in hours (`train.qr_for_step`). At the defaults every setting is what it was
  (tested). The limits: station keeping past an hour moves the balloon about the 50 km radius in a step (at
  3 h, about twice it, DESIGN 54 of balloon_sim); the fleet tasks below 30 min make the GP belief condition on
  hundreds of readings a step. A fleet task's cost is summed over its moves, so it grows with the number of
  moves: compare costs only at one step.

**2.2 Fleet station keeping is coverage** (`env.StationFleetEnv`, `StationKeepingFleet-v0`, 2026-12-04). N
balloons hold one station: it counts as held while any balloon is within 50 km. This is the simulator's own
fleet station objective (`fleet.fleet_cost`, `covered_fraction`), so the env's score is the number `fleet.fly`
gives any controller (tested, coasting). Each balloon acts and moves as `station_env` moves one; every balloon's
readings go into one shared buffer of station_env's span per balloon, so each belief is corrected by the whole
fleet's readings. For shared station MPC, the planner uses every sixth move's complete set
of measurements from all balloons. At the default step that gives one reading per balloon every 18 min.
The shared reward is BLE's, for the balloon nearest the station. Each balloon's observation is
`station_env.observe` for it, then two numbers: the nearest other balloon's distance to the station (squashed as
BLE squashes distance) and whether some other balloon is already within the radius. The balloons start on the
simulator's 150 km ring about the station (`TaskConfig.spread_km`). References: coast, greedy and MPC through
`fleet.fly`. No learned baseline yet: QR-DQN is BLE's one-balloon agent, and PPO is built for the fleet tasks'
observation.

**2.3 The headline value per task.**
- Station keeping: time within 50 km (TWR50, DESIGN 55).
- Fleet tasks: the objective's distance summed over the moves (`fleet_cost`, km, lower better). This is what
  the planner minimises and what the sweeps report.
- `info["score"]` also gives a plain per-task number: the fraction of balloons arrived (reach), the fraction of
  waypoints visited, or km from launch (max distance).

**2.4 Task settings can be overridden** (`make_task(name, **TaskConfig fields)`, or `task_kwargs` in
`gym.make`). The registered IDs are the defaults; any change is visible in the call.

**2.5 Cooperation is a switch, with and without the cooperative belief** (`balloongym/cooperation.py`,
`make_task(..., sharing=, planning=)`, 2026-12-10). A fleet's `sharing` is "shared" (the cooperative belief: every
balloon's readings correct every balloon's belief, the simulator's fleet) or "own" (each balloon's readings correct
its own belief only). The reference MPC also takes `planning`: "joint" (the fleet's climbs planned together against
the fleet's objective, fleet.mpc) or "own" (each balloon plans itself alone against the same objective). Positions
are shared in every mode. "shared"/"joint" is fleet.mpc unchanged; the other three are built from fleet.plan one
balloon at a time, so a mode off the default costs N plans a replan. A learned policy sees `sharing` only: with
"own" each balloon's observation row is rl.observe on its own readings (FleetEnv), or station_env.observe on its
own buffer (StationFleetEnv), and `cooperation.ppo_controller` flies a PPO policy the same way through fleet.fly.
- Tested: a fleet of one is the same either way; an own-belief row equals rl.observe given that balloon's readings
  alone; the own-belief env and controller fly the same flight; an own-belief station balloon sees exactly what a
  lone balloon given the same moves sees; one balloon planning alone is fleet.mpc's flight.
- Why both switches: cooperation could pay through measurements (one balloon's reading corrects another's
  forecast) or through planning (balloons take turns over a station, split the waypoints). Shared/joint minus
  own/own is what cooperating is worth; the mixed modes split it. The meeting of 2026-12-04 expected it to matter
  most for station keeping, where several balloons can cover one point.
- The simulator's own trainers (PPO, QR-DQN) fly the shared belief; an own-belief policy is trained through the
  Gymnasium environment with any RL library.

**2.6 BLE's balloon as an option** (`balloongym/physics.py`, `physics="ble"`, 2026-12-10). The default balloon is
the simulator's kinematic one. "ble" re-implements BLE's superpressure balloon in JAX from its source
(google/balloon-learning-environment, env/balloon/): quasi-steady buoyant ascent, envelope volume and superpressure,
venting through the valve to rise, the ACS compressor (BLE's power and efficiency tables) to sink, the gas
temperature (BLE's thermal model), solar panels and a battery with day and night loads, and BLE's three safety
layers (power, envelope, altitude) in its order, on 10 s substeps. A station-keeping action is BLE's: UP, STAY or
DOWN held for the step. Every other controller asks for a climb in km and a tracker vents or pumps toward it each
substep, so MPC, the fleet tasks and every reference fly the same physics; the planner still plans with the
kinematic model, which is now a model mismatch. A failed balloon (burst, zero pressure, flat battery) ends a
station episode, terminated, as in BLE, and drifts uncontrolled in a fleet; the references report `failed`.
Observations gain battery charge, superpressure over its limit and day or night.
- Differs from BLE: the standard atmosphere is the midpoint of BLE's two profiles (BLE draws one per episode); the
  sun is Cooper's declination and the hour angle, not NOAA's algorithm, from `day_of_year` at the record's start
  (a split's own by default: 181 for July's records, 365 for January's); the wind is read every substep; upwelling
  infrared fixed at 250 W/m^2; the balloon starts in balance at the launch altitude (raised to its ceiling, about
  19.2 km, if launched above it).
- Measured on synthetic wind: venting 2 h raises the balloon about 2 km, pumping 4 h lowers it about 4 km; a
  night's load matches 183.7 W; a 1 km climb asked over 3 h is flown to within 0.3 km.
- Not checked: that it matches BLE step for step (BLE is not installed here; a side-by-side run is the check).

## 3. Environment semantics

**3.1 The fleet env's step is `rl.episode`'s move, reordered for reset/step.**
- `reset` gives the first observation.
- Each `step`:
  1. moves the balloons in the true wind;
  2. charges `rl.move_cost` with the flags from before the move;
  3. updates the flags;
  4. reads the wind at every balloon;
  5. adds the readings to the belief;
  6. builds the next observation with `rl.observe`.
- Tested (measured):
  - The return of a coast episode equals −`fleet.fly`'s cost / 1,000 for the same launch and forecast.
  - The first observation equals `rl.episode`'s.

**3.2 Reward = −(move cost) / 1,000 km**, `RLConfig.reward_km`, so the return is −cost / 1,000. Unchanged from
PPO's training, so a policy trained either way sees the same reward.

**3.3 Reach and waypoints terminate when done**: every balloon has arrived, or every point is visited.
- `rl.episode` never terminates. It runs all 50 moves, and the cost is zero after arrival.
- Terminating loses no reward, and gives Gymnasium users a real `terminated` signal.
- Station keeping and max distance only truncate, at the time limit.

**3.4 After the episode ends, `step` changes nothing and returns reward 0.** The state is frozen with
`jnp.where`, so vmapped batches of episodes can run a fixed number of steps.

**3.5 Station keeping's step is `station_env.env_step` exactly** (tested, measured). The env adds a count of
steps within the radius, for the score.

## 4. Observation, forecast and belief

**4.1 The fleet observation is `rl.observe`, unchanged:** 11 + 2 × levels numbers per balloon (DESIGN 50, 52).
- `view` ("column", "patch", "ahead") is exposed.
- The Gymnasium box is ±50 and observations are clipped to it. Every feature is scaled to about ±1. The bound
  exists because the env checker objects to infinite bounds; nothing is ever near it (assumed).

**4.2 The fleet forecast is the GP error, read at points** (`rl.forecast_at`).
- Kernel: `BeliefConfig`: 544 km, 1.3 km, 9.1 h, fitted to a day-old forecast's error.
- σ is fixed per environment at the task's own (3.2 m/s by default; `sigma_ms` changes it).
- `rl.train` samples σ from a ladder; `train_ppo` defaults to the one σ and takes `sigmas` for a ladder.
- Why fixed: a benchmark task should be one problem. Robustness across σ is a benchmark setting to define
  later, not the default.

**4.3 `learns=True` by default.** The belief is the GP posterior mean given every reading the fleet has taken
(see the README). `learns=False` gives the raw forecast, as `rl_blind`.
- Why on: real balloons correct their forecast with what they measure (Bellemare et al. 2020).
- Found while testing (measured, 8 launches on synthetic wind): one reading cuts the belief's error at the
  levels beside the balloon by about a third on average. Between launches it varies from 2.2 → 0.6 m/s to
  almost nothing. A reading says little about levels a few km away (the 1.3 km altitude length), and altitude
  is the only control. This is the simulator's behaviour, not a bug: the observation matched `rl.episode`'s
  exactly.

**4.4 Station keeping's forecast is persistence; its belief uses the measured kernel** (DESIGN 57).
- The belief uses the latest 48 readings, one every 18 min.
- σ is `degrade.error_size` of the record's own persistence error over the launch band, as QR-DQN's script
  sets it.
- `MeasuredKernel` is loaded from `sim/data/measured-kernel-2026-11-18.json`, copied from `results/`.

**4.5 Readings are capped at what the simulator holds:**
- fleet: every move of every balloon (`n_moves × N`);
- station keeping: a 48-slot ring.

## 5. Actions

**5.1 Fleet tasks are continuous by default:** a climb in [-1, 1] of the 1.1 km cap per move.
- PPO's policy outputs `cap × tanh(u)`, which is the same space.
- `action="discrete"` maps 0, 1, 2 to up, stay, down at the full cap.

**5.2 Discrete actions are 0 up, 1 stay, 2 down everywhere**, which is `station_env`'s convention (UP=0).
v0.1 used 0 = down; changed so both families agree.

**5.3 One balloon gets a flat observation and a scalar action; a fleet gets (N, obs) and (N,).** The policy
is meant to be shared across balloons, as MAPPO with parameter sharing is.

**5.4 A vector environment for every ID** (`vector_env.BalloonGymVectorEnv`,
`gym.make_vec(id, num_envs, vectorization_mode="vector_entry_point")`). One jitted call vmaps the core env's
step over the batch. Autoreset is Gymnasium's default, next-step (tested). Each environment draws its own launch
and forecast error from the same pool.

## 6. Launches and seeds

**6.1 Three disjoint seed ranges, the sweeps' own:**

| use | seeds |
|---|---|
| test | 0–31 |
| training | from 100,000 (`RLConfig.seed_offset`) |
| QR-DQN validation | from 200,000 |

Training never sees a test launch. Test results compare with every sweep result on the same seeds.

**6.2 Launches are drawn once, outside jit, and `reset` picks from the pool.**
- `task.draw_task` uses Python control flow (it tries 1,000 starts and keeps the first whose goal fits), so it
  can't run inside jit. `rl.training_missions` and `qrdqn.missions` pool launches for the same reason.
- `gym.make(..., launches=256)` sets the pool size; `test=True` uses the test seeds.

**6.3 Each launch starts at its own time in the record** (`records.start_hours`, 2026-12-02). The seed alone
fixes the start: a frame drawn uniformly between 24 h after the record's first frame (so a persistence forecast
has its history) and the last start that leaves the episode plus 12 h (the reference MPC's furthest look past its
last step) inside the record. `env.launch_config` sets `TaskConfig.start_hours` per launch before the
simulator's own `draw_mission`, so nothing in `sim/` changed: the simulator already carries time in each
balloon's state, and the GP forecast error is continuous in time (checked: an MPC flight starting at hour 60
flies and scores). `make_task(..., starts="zero")` puts every launch at hour 0, as every sweep did, and the
"sweep" split uses it, so balloongym's numbers can be checked against the sweeps' rows.

## 7. Benchmark scoring

**7.1 Every controller is flown by `fleet.fly`** with `cells.keys(seed)` for launch, forecast error and flight.
Learned policies are flown the same way, PPO through `rl.controller` and QR-DQN through `qrdqn.evaluate`.
- Why: one simulator scores everything, and the numbers line up with Shaurya's sweeps.

**7.2 References and their beliefs:**

| controller | fleet tasks | station keeping |
|---|---|---|
| coast | never climbs | same |
| fixed_plan | plans once on the forecast mean | not run (DESIGN 55 dropped it) |
| mpc | `fleet.mpc` on the GP belief, readings on | `fleet.mpc` on the measured-kernel belief (the readings arm) |
| mpc_blind | readings set aside | plans on the persistence forecast as a plain field |
| mpc_truth | the planner on the true wind | same (the fidelity sweep's top) |
| hindsight | whole remaining flight on the truth every move | not run (960-step plans) |

**7.3 `value`, higher better:** TWR50, or −summed cost.

**7.4 Report raw values.** For station keeping, a TWR50 of 0.25 means 12 hours within 50 km during a
48-hour flight. Travel tasks report distances in kilometres. Show coast, MPC and other controllers in the
same units, with the mean, IQM, 95% bootstrap interval and spread across policy seeds where available.

**7.5 `summary` gives the mean, IQM and a 95% bootstrap interval.** IQM follows Agarwal et al. 2021, the
field's default for RL results (assumed).

**7.6 Reference results on synthetic wind, 4 launches (measured):** coast < MPC < hindsight on every task.
These aren't benchmark numbers (synthetic wind, 4 launches). They show the scoring orders controllers
correctly. About 10–20 s per MPC or hindsight flight on a laptop CPU.

| task | coast | MPC | hindsight |
|---|---|---|---|
| station keeping, TWR50 | 0.05 | 0.17 | n/a |
| reach, summed km | 126,702 | 45,270 | 33,866 |
| max distance, final km from launch | 2,297 | 4,857 | 5,468 |
| waypoints, summed km | 267,796 | 63,864 | 47,271 |

## 8. Training

**8.1 PPO is `rl.train`, unchanged.** `train_ppo` draws the training launches and passes the task's settings.
`RLConfig` defaults are PPO's usual and untuned (the simulator's own note).

**8.2 QR-DQN is `qrdqn.make`, run in the loop `scripts/train_qrdqn.py` uses:**
- validate on 64 launches every 5,000 vector steps;
- keep the best-on-validation weights;
- the test seeds choose nothing.

**8.3 Saved formats:**
- **PPO:** a pickle with params, `rl.Spec`, `RLConfig`, the curve and the task.
- **QR-DQN:** `params_best.npz` (layer i, part j as "i_j"), `config.json` and `curve.jsonl`.
- `evaluate.py` reads either. It rebuilds QR-DQN's network from `config.json`, so non-default sizes score
  correctly.

## 9. Wind

**9.0 `gym.make(..., wind=)` takes a split by name:** "train", "test", "season" (the task's record for that
month, `records.path`) or "sweep" (the sweeps' records, every launch at hour 0), as well as "synthetic", a path
or a `Wind`.

**9.1 `load(path)` reads the project's ERA5 records with `sim.wind.load_record`.** It takes the record's own
persistence forecast (`forecast_u/v`) when there is one; otherwise it builds one by shifting frames 24 h.

**9.2 `synthetic()` is for tests and getting started only.** It is a global field:
- 3 h frames over 10 days, 10 levels from 14.3 to 20.2 km (the records' band), 2.5°;
- a mean wind that turns from westerly at the bottom to easterly at the top;
- smooth random structure (about 1,000 km, 1.5 km, 24 h).

It isn't a model of real weather and no result should be reported on it.

**9.3 The synthetic persistence forecast holds the first frame for the first 24 h.** There is no history
before hour 0, and episodes start at hour 0 (6.3). So the first day of a synthetic episode has a frozen
forecast. Real records carry a true earlier field.

**9.4 Wind sources: one wind, a pool, or a generator** (`balloongym/sources.py`, 2026-12-04). `wind=` takes a
source as well as a single wind. A pool flies records in a shuffled turn; a generator calls `sample(i)` for chunk
i of new weather, its only interface. A source changes wind every `wind_every` episodes, not every episode: one
chunk of weather holds many launches, each from its own place and time, so a slow generator (a diffusion model
takes many network passes a frame) is asked for a chunk rarely, and the next chunk is made in a background
thread while the current one flies. The vector env moves the whole batch at once, cutting running episodes short
(truncated), so the batch never mixes winds. Fixed per source, from its first wind: the grid shape (so no
recompiling), station keeping's error size, and a fitted kernel. A new chunk redraws the launch pool in it (a few
seconds for 256 launches, measured on synthetic wind).
- Why chunks and not live sampling inside the step: the step is one compiled JAX call over thousands of
  balloons; a PyTorch generator can't run inside it, and the forecast and planner need the wind ahead in time
  and at every level, so a chunk is what an episode needs anyway.

**9.5 The kernel fitted to the wind flown** (`balloongym/kernels.py`, `kernel="fit"`). The defaults were fitted to
ERA5 (station keeping: eight weeks of tropical persistence error; fleet tasks: July 2021, 20N to 50N). "fit" runs
the same procedures on the chosen wind: `scripts/measure_error_covariance.py` with `fit_measured_kernel.py` for
station keeping, `fit_kernel.py` for the fleet tasks, read from a `Wind`. Tested equal to the scripts on a 2
degree field. Two changes for other grids: the spacing is read from the wind, and an east offset is in km at the
band's middle latitude (cos 0 = 1 in the tropics, so the tropical numbers are unchanged). On the fleet tasks the
fit sets the error's size too, unless `sigma_ms` is given. Station kernels are cached as JSON by the wind's
contents (`BALLOONGYM_CACHE`).
- Not yet checked: that the fit on the July 2021 global record gives back 3.2 m/s, 544 km, 1.3 km, 9.1 h, and on
  tropical records the shipped measured kernel. Both need the ERA5 records (Unicorn).

**9.6 Earth2Studio data sources** (`balloongym/earth2.py`). Earth2Studio is NVIDIA's inference layer over
PhysicsNeMo models; every source in it, generative or reanalysis or forecast, is `source(time, variable) ->
DataArray (time, variable, lat, lon)`. `earth2.generator` wraps one as a balloongym generator, with no
earth2studio dependency. Levels are hPa ("u50") or ERA5 model levels ("u55k", ARCO_ERA5's naming); altitude is
the simulator's isothermal-layer conversion. Known from Earth2Studio's code (2026-12-04, read, not run):
- CBottle3D's u and v are at 1000, 850, 700, 500, 300, 200, 50 and 10 hPa: near the band only 200 (11.8 km)
  and 50 (20.6 km), so a balloon between them flies a straight-line blend.
- CBottle3D samples each timestamp independently (one diffusion sample per time, no state carried), so its frames
  don't form weather in time. `earth2.coherence` measures the frame-to-frame correlation and the generator warns
  below 0.8. A fine-tuned cBottle needs a temporal model (cBottle-video, or stratodiff's time tiling) to fly.
- ARCO_ERA5 has model levels, so `levels=earth2.MODEL_BAND` should give the same wind as balloongym's own records (same levels, same 2 degree points; not run).

**9.7 Random winds: the simplest baseline** (`wind.random_field`, `wind="gp" | "gp_ble" | "simplex"`). A mean
profile (synthetic()'s shear, or zero) plus one draw of a random field at RMS `variability_ms` (6 m/s): "gp", our
Gaussian process with the kernel fitted to the day-old error (lengths changeable); "gp_ble", BLE's GP prior;
"simplex", BLE's simplex noise. They are the simulator's own error fields (sim.degrade), drawn as the wind itself.
`sources.random_generator(kind)` gives a fresh one every chunk. Smooth enough to steer in, and nothing like
weather: a sanity environment, and a floor for what generated wind has to beat. The fields are not periodic in
longitude, so a balloon crossing 0 degrees meets a seam.

**9.8 PhysicsNeMo and cBottle** (`balloongym/cbottle.py`, `balloongym/healpix.py`). PhysicsNeMo is NVIDIA's
framework for training physics models; cBottle (NVlabs/cBottle, built on it) is its climate diffusion model, and
Earth2Studio serves its checkpoints. Two ways in:
- Earth2Studio's `CBottle3D` through `earth2.generator` (9.6): independent samples per time, snapshots only.
- Earth2Studio's `CBottleVideo`, the temporally coherent model as a prognostic model (12 frames 6 h apart per
  video, 0.25 degree or HEALPix), through `earth2.prognostic_generator`: chunk i is its forecast from start + i
  chunks, from no initial state (all-NaN input, conditioned on time and sea-surface temperature). This is the
  PhysicsNeMo-wrapped cBottle: Earth2Studio's PR 1301 (draft, 2026-10-28) samples it with PhysicsNeMo's diffusion
  solvers (`physicsnemo.diffusion.samplers`), with the solver and its step count configurable, the speed lever.
  `earth2.frames` reads any Earth2Studio prognostic iterator, so FourCastNet or SFNO started from ERA5
  (`initial=`) fly the same way. Tested on a stand-in model with CBottleVideo's dimensions, not on the real one.
- cBottle-video, the temporally coherent model, run with cBottle's own script (`scripts/inference_coarse_video.py`,
  6-hourly frames, HEALPix nside 64), whose NetCDF output `cbottle.read` and `cbottle.pool` turn into wind: each
  channel ("U50", "V200") from HEALPix RING onto the benchmark's grid by the mean of the pixels in each cell
  (`healpix.to_grid`, numpy, checked against healpy's pixel centres), frames sorted, repeats dropped.
- Its winds near the band are 200 and 50 hPa only (9.6); a fine-tuned model's levels are passed as `levels`.
- Not run: no cBottle checkpoint or GPU here. Checked on files written in cBottle's layout.

## 10. Known limits and open questions

- **Nothing has run on ERA5 yet.** The records are built on Unicorn (12.2); the first runs go there.
- **No real training runs yet.** PPO and QR-DQN are only tested for a few steps.
- **The measured kernel was fitted in the tropics** and is used wherever station keeping launches (it launches
  in the tropics, so fine for now).
- **BLE's physics is an option, not checked against BLE itself** (2.6).
- **Two of the plan's five settings are not in `protocol` yet:** wind transfer (needs a generated-wind
  record: our generator's or BLE's VAE) and region (train in the tropics, test at mid-latitudes; station keeping
  launches only within 10 degrees of the equator now).
- **Speed:** the reference MPC takes 10–20 s a flight on CPU. A full 32-launch reference table per task wants
  the cluster.

## 11. Testing

- `tests/test_runs.py`: launches start at the seed's time and inside the record; the record builder on a fake
  ARCO store writes records the simulator loads, value for value; the plan pairs training with evaluation and
  writes no file twice.
- `tests/test_balloongym.py` (18 tests):
  - equivalence with the simulator: fleet return against `fleet.fly`, the first observation against
    `rl.episode`, station steps against `station_env`;
  - readings improve the belief on average;
  - Gymnasium's `check_env` on every registered ID;
  - a rendered episode;
  - MPC beating coast through the benchmark;
  - a short PPO and QR-DQN train-then-score each.
- `tests/sim/`: the simulator's own 127 tests, run against the copy.

See also `README.md` (how to use it) and `../docs/benchmark-paper-plan-2026-11-19.md` (what the paper needs).

## 12. Runs

**12.1 One plan, `balloongym/protocol.py`.** It lists every job of the benchmark: the reference controllers on
every test launch, the policies trained (5 seeds each), and each policy's evaluation. `scripts/submit.py` turns it
into Slurm arrays and nothing else decides what runs. Settings (the plan's, each changing one thing):

| setting | trained on | scored on | what |
|---|---|---|---|
| control | train month | test month | every task, every reference, PPO and QR-DQN |
| season | train month | season month | the same policies and references, opposite season |
| forecast_shift | train month, error 0.64 m/s | test month, error 3.2 m/s | PPO trained on about BLE's error size |
| fleet | train month, 4 balloons | test month | every task; coast, MPC, hindsight, PPO; MPC in every cooperation mode (2.5) |
| physics | (none) | test month | every task with BLE's balloon (2.6); coast, greedy (station), MPC |

0.64 m/s is a fifth of the day-old error, from the fidelity results' "about five times better" (assumed close
enough; the fidelity sweep did not measure BLE's simplex size in m/s on the fleet tasks' error model).

**12.2 Records: ARCO ERA5, model levels 49 to 66** (`balloongym/era5.py`, `scripts/make_record.py`), the levels
the project's generator and every record so far use. Altitude per level is the standard-atmosphere height at a
standard surface pressure (L137 a, b; the ISO 2533 layer `sim.degrade.pressure_pa` uses): 20.22 to 14.33 km,
the synthetic field's band. Two records a month from the same download: tropics (30S to 30N, 18 levels,
hourly) for station keeping, global (80S to 80N, every third level, 3-hourly) for the fleet tasks. ERA5's own
points every 2 degrees, not averages. Each record carries the day before its month.
Not checked against the sweeps' records (the July 2021 records and their builder are on Unicorn only): the
sweeps' global record is described as 14.8 to 20.2 km at six levels (DESIGN 32 of balloon_sim); this one's six
are 15.0 to 20.2 km. `--split sweep` flies the old records for a direct comparison.

**12.3 Splits: train July 2021, test July 2022, season January 2022** (`records.PERIODS`). Test is a year after
train in the same season, so the control setting tests new weather, not a new season. July 2021 also holds the
sweeps' 10 days, so training sees the weather every sweep flew; nothing is scored there.

**12.4 One job per reference flight, one per policy evaluation.** An MPC flight takes 10 s to minutes and
hindsight more, so the 2,048 reference flights are separate array tasks: a failure costs one row, and a time
limit per controller (`protocol.MINUTES`) keeps short ones from waiting behind long ones. Each job writes its
rows to its own file, renamed into place when whole, so a file that exists is complete (`--resubmit` relies on
it). Learned-policy evaluation is one job per policy: training task i and evaluation task i are paired with
`aftercorr`.

**12.5 Smoke first.** `run_all.sh check` submits the same plan small (2 launches, 2 policy seeds, 2 PPO
iterations, 1,000 QR-DQN steps) through Slurm, and `run_all.sh submit` refuses to submit the full run until
every smoke job wrote its output. `submit.py --smoke --wind synthetic --local` runs the pipeline on a laptop.
