# BLE's balloon in BalloonGym: faithfulness, speed, transfer

Measured Dec 16–17 2026. Every number is **measured** by us unless marked otherwise. 2021 only: nothing from the 2022
test year was opened, scored or printed. Ledger entry: "BLE's balloon physics in BalloonGym · physics1" in
[EXPERIMENTS.md](../EXPERIMENTS.md). Numbers in `physics.json`, built by `physics.py` (commands at the end).

**In short.**

- **Faithful after two bug fixes.** Driving BLE's own `balloon.Balloon` and BalloonGym's `physics="ble"` with the same
  21 fixed action sequences (3 launches × 7 sequences × 960 steps, zero wind), altitude differs by 12 m RMS (median
  run; 0.9 % of the range flown), 53 m RMS and 299 m max in the worst run. Before the fixes it was 1.6 km RMS: the
  compressor pumped about 10× too fast, because BLE's pump-efficiency table is not what its source layout suggests
  (scipy's `interp2d` reads it in the other order) and physics.py had transcribed the layout. Most of what remains is
  the sun (Cooper's formula, up to 2.7° from BLE's NOAA calculator): with a NOAA port swapped in for diagnosis only,
  altitude RMS halves to 5.8 m and the battery agrees to 1.5 Wh RMS. "Equation for equation" now holds for the
  balloon, envelope, ACS, thermal, power and safety equations; it does not hold for the sun (see the list of
  differences).
- **Speed with BLE's balloon on.** One core: 13,346 steps/s (kinematic 370,443 in the same job, 28× faster; BLE 68,
  so 196× BLE). One GPU: 2.4M steps/s at 16,384 balloons (kinematic 42.8M, 18×; 35,000× BLE's one core). Training
  setup C's learner with BLE's balloon: 7,901 transitions/s (kinematic 13,740 in the same job, 1.7×; BLE's trainer
  23.2, so 341×). 40M transitions would take about 84 min (extrapolated).
- **Transfer.** The five ERA5 `limited` policies (trained on the kinematic balloon) hold 14.97 ± 0.19 h of 48 within
  50 km on 2021 validation with the kinematic balloon and 12.39 ± 0.24 h with BLE's: −2.57 h (95 % bootstrap over
  launches −3.66 to −1.56), every seed loses 2.3–3.0 h. Still 3.6× drift (3.46 h). No balloon failed; the policies
  ran the battery down to 118 Wh (median launch 167 Wh, of 3,059).

## 1 · Faithfulness against BLE's own balloon

**Setup.** BLE commit `72082fe`, installed as in speed1 (`speed1/ble-pip3`, Python 3.9, scipy 1.7.1), source
unmodified; job 151591 (dean-compute-02, 1 core, 64 s for all 21 runs). `balloon.Balloon.simulate_step` is called
directly with BLE's safety layers, a zero `WindVector`, 3-min steps of 18 × 10-s substeps, starting from
`stable_init.cold_start_to_stable_params`. BLE's atmosphere is pinned to the midpoint of its two lapse-rate profiles
(BalloonGym's) by setting the `Atmosphere` object's `_lapse_rates` and re-running its own initialisers; upwelling
infrared is pinned to 250 W/m² (BalloonGym's fixed value; BLE samples it per episode). BalloonGym: `physics.start` at
the same pressure, date, latitude and longitude, then `physics.safety` + 18 × `physics.substep` per step (exactly
`physics.act`, with the applied action kept), float32, laptop CPU.

Launches: Jul 1 2021 00 UTC, 5°N 30°E, 9,000 Pa; Jan 15 2021 12 UTC, 8°S 100°E, 7,000 Pa (launched at sunset);
Apr 10 2021 06 UTC, 0° 110°W, 11,000 Pa. Sequences: all STAY, all UP, all DOWN, 2-h blocks DOWN/STAY/UP, three
uniform random (seeds 0–2). No balloon failed in either simulator, so failure handling is not tested here.

**Per variable, over the 21 runs** (RMS: median run and worst run; % of the range BLE's trace spans, median run):

| variable | max abs diff | RMS median / worst | RMS, % of range (median) | max, % of range (median) |
|---|---|---|---|---|
| altitude (m) | 299 | 12.4 / 53.3 | 0.89 % | 2.1 % |
| pressure (Pa) | 596 | 15.1 / 95.7 | 0.81 % | 2.2 % |
| superpressure (Pa) | 199 | 11.9 / 31.8 | 1.75 % | 11.3 % |
| battery (Wh) | 180 | 16.0 / 53.9 | 0.62 % | 2.0 % |
| air in ballonet (mol) | 530 | 15.0 / 92.3 | 0.47 % | 2.0 % |
| gas temperature (K) | 4.6 | 0.28 / 0.73 | 1.22 % | 10.2 % |
| solar elevation (°) | 2.70 | 0.76 / 1.92 | 0.57 % | 1.1 % |
| applied action (after safety layers) | — | — | agrees on 99.94 % of steps | — |

**Before and after the fixes, and what the rest is** (altitude and battery, median-run RMS / max):

| physics.py | altitude RMS / max (m) | battery RMS / max (Wh) | superpressure RMS (Pa) | applied actions agree |
|---|---|---|---|---|
| before (as written, with the tracker patch) | 1,590 / 3,675 | 35 / 869 | 228 | 98.9 % |
| **after the two fixes (the package now)** | **12.4 / 299** | **16 / 180** | **11.9** | **99.94 %** |
| diagnostic: + NOAA sun (not in the package) | 5.8 / 163 | 1.5 / 24 | 4.7 | 99.98 % |
| diagnostic: + NOAA sun, float64 | 5.7 / 161 | 0.13 / 22 | 4.7 | 99.98 % |

Figures: `physics_traces_<launch>.png` (altitude, superpressure, battery, gas temperature; BLE dashed over
BalloonGym, one column per sequence) and `physics_traces_before_fix_jul-5N-30E-9000Pa.png` (before the fixes).

**Discrepancies found, with causes.**

1. **Pump efficiency (bug, fixed).** BLE's `acs.py` lists 52 efficiencies laid out as 4 power rows × 13 pressure
   ratios and passes them flat to `scipy.interpolate.interp2d(ratio, power, z)`, which reads them ratio-major (13 × 4).
   Measured in BLE's venv: `get_fan_efficiency` gives 0.037 at ratio 1.09 (153 W), 0.000 at 1.20 (300 W), 0.23 at
   1.30 (400 W); its value on the grid equals the flat list reshaped (13, 4). physics.py had the 4 × 13 reading
   (0.32, 0.20, 0.16 there), so it pumped up to ~10× faster (86 against 7.7 mol per step at 9,000 Pa). Fixed by taking
   BLE's table as BLE computes it. Whether BLE's authors meant the other reading is beside the point: BLE's balloon and
   every BLE agent run with this one. Test: `test_the_pump_efficiency_is_bles_as_scipy_reads_it`.
2. **Power safety layer's sunrise hysteresis (bug, fixed).** BLE keeps the layer in night mode until 30 min after
   sunrise and counts the night's load to that time; physics.py stopped at sunrise. Added (`SUNRISE_HYSTERESIS_H`).
   Small effect on these runs.
3. **The sun (deliberate approximation, not changed).** Cooper's declination and a plain hour angle, no equation of
   time and no refraction: up to 2.7° from BLE's NOAA elevation (Jan 15: the equation of time is −9 min), so sunrise
   and sunset shift by up to ~15 min. It decides day and night for charging, loads and the power layer, and the
   gas's solar heating; in the Jan launch (at sunset) BLE starts in day and BalloonGym in night. It is the largest
   remaining source of difference (table above). physics.py's docstring had said "within a fraction of a degree
   (assumed, not measured)"; corrected to the measured value. A JAX port of BLE's NOAA calculator exists in
   `paper/benchmark/physics.py` (`_noaa_sun`, diagnostic only) if the package should adopt it; it needs the record's calendar
   date, not only `day_of_year`.
4. **Threshold timing (residual).** The 4 disagreeing actions in the worst run (Jan, all DOWN, 299 m max) are one step
   earlier or later at the power layer's pause and the altitude layer's 50,000-ft floor, reached when the two
   balloons are a few metres or Wh apart.
5. **Float32.** BalloonGym runs in float32: the battery drifts by up to ~8 Wh over 48 h against float64 (table).
6. **BLE's lagged ambient temperature (assumed cause of the last few metres, not tested).** BLE computes buoyancy and
   convection from the ambient temperature at the previous substep's pressure; physics.py from the current one.

**Verdict.** With the two fixes, physics.py reproduces BLE's balloon to about 1 % of the altitude range flown (median
run) and to 3 % or better in the worst run, and its safety layers make the same decision on 99.94 % of steps.
The sun is the one component that is not BLE's, and it accounts for about half of what remains.

## 2 · Speed with BLE's balloon on

Same measurement as speed1's `bg_speed.py` (station keeping, ERA5 2021-01 validation record, 256 missions,
pre-drawn random actions, one 960-step episode per `lax.scan`, `StationEnv.reset/step`), both balloon models in one
job. dean-compute-02: Xeon Gold 6448Y, RTX 6000 Ada (driver 580.159.03); JAX 0.10.2. One core: job 152568
(`taskset` to one core, thread variables 1, median of 30 episodes). GPU: job 152700 (median of 5).

| setting | kinematic steps/s | BLE balloon steps/s | kinematic ÷ BLE balloon | BLE balloon ÷ BLE as shipped (68/s) |
|---|---|---|---|---|
| one CPU core, 1 balloon | 370,443 | 13,346 | 27.8× | 196× |
| one GPU, 128 balloons | 324,529 | 18,430 | 17.6× | 271× |
| one GPU, 1,024 | 3.54M | 161,239 | 21.9× | 2,371× |
| one GPU, 4,096 | 10.8M | 599,547 | 18.0× | 8,817× |
| one GPU, 16,384 | 42.8M | 2.40M | 17.8× | 35,363× |

A 960-step episode with BLE's balloon takes 6.1–6.9 s on the GPU at every size (18 substeps a step, all in
sequence), so the GPU is far from saturated at 16,384. The kinematic one-core row reproduces speed.md (373,345); the
kinematic GPU rows are below speed.md's (57.8M at 16,384) in this run, with episode times varying between 0.28 and
0.38 s from repeat to repeat in both runs: compare models within a job, as the ratio column does. The comparison with
BLE's 68 steps/s (speed.md, measured) still compares different amounts of work per step: BLE also refreshes its GP
wind observation each step (59 % of its step time, speed.md's profile).

**Training throughput.** `transfer_train.py` cannot fly BLE's balloon with a flag alone: `train_transfer` refuses
`physics != "kinematic"`, and the learner (`balloongym/sim/qrdqn.make`) calls `station_env` functions directly. Both
live outside this task's files, so no `--physics` flag was added. Measured instead with setup C's unchanged learner
(`qrdqn.make`, 128 balloons, QR-DQN 3 × 256, Marco Polo exploration) whose station env is replaced, in the benchmark
process only, by a shim flying `balloongym.physics` (`physics.py train-speed`); ERA5 2019 Jan/Apr/Jul training records,
one per 960 vector steps; 10 min per model, job 152700, one RTX 6000 Ada; rate over the chunks after the first minute.
Not trained to completion, nothing scored.

| | kinematic | BLE balloon | ratio |
|---|---|---|---|
| transitions/s (setup C learner, no validation passes) | 13,740 | 7,901 | 1.74× |
| first chunk incl. compile | 15.8 s | 16.9 s | |
| against BLE's trainer (23.2/s, speed.md) | 592× | 341× | |
| 40M transitions (extrapolated) | 49 min | 84 min | |

The kinematic rate here excludes validation, so it is above speed.md's 11,146 (which includes it). Rewards were finite
throughout both runs. Plumbing it into `transfer_train.py` properly needs `train_transfer` to accept physics="ble" and
`qrdqn.make` to take the environment's reset/observe/step (the shim's three functions) instead of the module.

## 3 · Do policies trained on the kinematic balloon work on BLE's?

ERA5 `limited` arm of v2 (runs s1-4955, s2-5041-r1, s3-9873-r1, s4-11545, s5-15667; `params_best.npz`, the
checkpoint selected on these same launches), and drift (always STAY), on the 128 launches of 2021 validation
(`records/era5_val`, 12 windows, launch seeds as in training), σ = 3.2 m/s, 3-min steps, 48 h. BLE balloon: the 3
physics features are dropped from the observation, actions keep their meaning (UP vents, DOWN pumps), the sun from each
window's start date, a failed balloon would drift on to the end of the episode. Job 152700. Check: the five kinematic
scores reproduce each run's recorded `best_twr50` exactly (0.3151, 0.3060, 0.3104, 0.3117, 0.3160).

| hours of 48 within 50 km (2021 validation) | kinematic balloon | BLE balloon |
|---|---|---|
| limited policies, mean ± SD over 5 seeds | 14.97 ± 0.19 | 12.39 ± 0.24 |
| per seed | 15.12, 14.69, 14.90, 14.96, 15.17 | 12.09, 12.23, 12.59, 12.38, 12.68 |
| 95 % bootstrap over launches (seed mean) | 12.88–17.15 | 10.65–14.21 |
| drift (95 % bootstrap) | 3.49 (2.84–4.23) | 3.46 (2.84–4.18) |
| BLE − kinematic, policies (95 % bootstrap over launches, paired) | | −2.57 (−3.66 to −1.56); per seed −3.03 to −2.31 |
| failed balloons (640 policy flights, 128 drift) | — | 0 and 0 |
| lowest battery, policies (median launch's lowest) | — | 118 Wh (167 Wh) of 3,059 |
| lowest battery, drift | — | 824 Wh |

Reading: the policies keep most of their skill on BLE's balloon (12.4 h, 3.6× drift) but lose about a sixth of it.
They pump hard: the battery reaches 4–5 % of capacity on a typical launch, where BLE's power layer stops pumping at
night; drift is unaffected (−0.03 h). Why they lose 2.6 h was not analysed.

## 4 · Every known difference from BLE

From physics.py's docstring, updated here, and this comparison.

1. **Atmosphere.** BLE draws a mix of two lapse-rate profiles per episode; BalloonGym uses the midpoint. (Pinned to the
   midpoint in BLE for section 1.)
2. **Upwelling infrared.** BLE samples it per episode (logit-normal, ≥ 100 W/m²); BalloonGym fixes it at 250. (Pinned in
   section 1.)
3. **Sun.** Cooper's formula without equation of time or refraction against BLE's NOAA calculator: up to 2.7° (measured).
4. **Power layer's sunrise.** Computed analytically each step from BalloonGym's sun; BLE searches once at 3-min
   resolution and adds whole days.
5. **Ambient temperature lag.** BLE uses the previous substep's ambient temperature for buoyancy and convection.
6. **Precision.** float32 against BLE's float64.
7. **Wind.** BalloonGym reads the wind every substep and holds the balloon inside the record's latitudes; BLE holds the
   step's first wind and flies on a flat plane around the station. (Not tested here: zero wind.)
8. **Launch.** BalloonGym starts in balance at the launch altitude, raised to the ceiling (5,975 Pa, 19.2 km in the
   midpoint atmosphere) if launched above it; BLE samples the launch pressure between 6,500 Pa and the 50,000-ft floor.
   Thermal balance: BLE by 10 Newton steps from 206 K, BalloonGym by 40 bisection steps; same root (initial gas
   temperature equal to 0.01 K in section 1 when both start on the same side of sunset).
9. **Failure.** BLE ends the episode at a failure; `StationEnv` terminates too, while `benchmark.evaluate` and section
   3 fly a failed balloon on, drifting at its last height, so every launch is scored over 48 h. Status precedence when
   several happen in one substep differs (BLE: power over zero pressure over burst). Not exercised: no failures.
10. **Controllers asking for a climb** (MPC, fleet tasks) are flown by a tracker turning the climb into UP/STAY/DOWN each
    substep (dead band half the climb, 5–50 m: the collaborator's patch); BLE has no such path.
11. **Fixed in this task:** the pump-efficiency table (BLE's as scipy reads it) and the power layer's 30-min sunrise
    hysteresis.

## Package changes and tests

- `v2/balloongym/physics.py`: tracker dead-band patch from origin/benchmark-plan (applied as a patch, no merge);
  `start` computes the ceiling constant under `jax.ensure_compile_time_eval` (first call inside jit/vmap crashed);
  pump-efficiency table and power-layer hysteresis (above); docstring's list of differences corrected.
- `v2/balloongym/benchmark.py`: `evaluate(task, wind, policy_fn)` with physics="ble" flies `fly_station_ble` (was a
  ValueError) and also returns `failed` and `battery_min_wh`; the kinematic path is unchanged.
- `v2/tests/test_physics.py`: the patch's tracker test, plus `test_start_compiles_on_first_call`,
  `test_a_policy_function_flies_bles_balloon`, `test_the_pump_efficiency_is_bles_as_scipy_reads_it` (all `fast`).
- Runs (laptop CPU, JAX 0.10): `pytest tests/test_physics.py` 16 passed; `pytest -m fast` 48 passed, 3 skipped;
  `tests/test_golden.py` 5 passed (kinematic default bit-for-bit unchanged).
- Sanity check of the earlier probe (July 2021 record, 32 launches, drift): kinematic 3.09 h, BLE balloon 3.20 h, no
  failures, reproduced.

## Compute and commands

Jobs 151591 (BLE traces, 1 core, 1.4 min), 152418 and 152568 (one-core speed, 1 core, < 1 min each), 152700 (GPU:
speed, training throughput, transfer; 1 × RTX 6000 Ada + 4 cores, 67 min), all dean-compute-02, `dean` partition;
152420 cancelled before starting. **1.1 GPU-hours, about 4.6 allocated CPU-core-hours.** Scripts, logs and raw
outputs: `/share/dean/sps252/balloongym-transfer/physics1/` (`scripts/`, `logs/`, `out/`).

```
# BLE venv (speed1/ble-pip3), from /tmp
python physics.py ble-traces out/ble_traces.json
# BalloonGym (PYTHONPATH=v2); PHYS_SUN=noaa and JAX_ENABLE_X64=1 for the diagnostics
python physics.py bg-traces out/bg_traces.json
python physics.py compare out/ble_traces.json out/bg_traces.json physics.json physics_traces
python physics.py speed out/speed_cpu.json cpu ~/balloongym-transfer/records/era5_val/era5_tropics_2021-01_l18_6h.npz   # PHYS_REPS=30, one core
python physics.py speed out/speed_gpu.json gpu ~/balloongym-transfer/records/era5_val/era5_tropics_2021-01_l18_6h.npz
python physics.py train-speed out/train_ble.json era5_train/era5_tropics_2019-0{1,4,7}_l18_6h.npz ble   # and kinematic
python physics.py transfer out/transfer.json runs-limited/ era5_val/era5_tropics_2021-*_l18_6h.npz
python physics.py summarize physics.json out/speed_cpu_152568.json out/speed_gpu_152700.json out/train_kinematic_152700.json out/train_ble_152700.json out/transfer_152700.json
```
