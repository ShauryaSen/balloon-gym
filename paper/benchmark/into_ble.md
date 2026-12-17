# Trained in BalloonGym, flown inside BLE

Measured Dec 17 2026 on the lab cluster. Every number is **measured** by us unless marked **cited**. 2021 is the only
real-weather year read (Part A's validation); nothing from 2022 was opened. Ledger entry: "Trained in BalloonGym,
flown inside BLE · intoble1" in [EXPERIMENTS.md](../EXPERIMENTS.md), with the plan and the pre-registration written
before the jobs and before any flight inside BLE. Tables from `into_ble.json` by `into_ble.py`; figure `into_ble.png`.

**Summary.** Controllers trained in BalloonGym in about two GPU-hours each fly inside unmodified BLE with no failures, but
none of the three rows reaches the pre-registered "competitive" line (station_seeker's lower bound 28.5 %). Best was ERA5 +
BLE's balloon (row A): 28.4 ± 1.3 % TWR50 over 5 seeds, 0.1 points short. Next was the simple-balloon set (row S): 28.1 ± 1.0 %.
The set trained on BLE-like generated weather (row B) did worst: 25.4 ± 0.9 %. For comparison, perciatelli44 scores 34.9 %
and station_seeker 31.7 %. Training with BLE's balloon on ERA5 reached 15.50 ± 0.31 h of 48 on 2021 validation under BLE's
balloon, against 12.39 ± 0.24 for simple-balloon-trained controllers flown on BLE's balloon (all measured).

![Flown inside BLE](into_ble.png)

## Part A · setup C trained with BLE's balloon on ERA5

Setup C (3 × 256 QR-DQN, 40M transitions, the `limited` arm's launch table, day-old forecast, σ = 3.2 m/s) trained with
`physics="ble"`. The trainer's state is BLE's balloon. The policy also gets the 3 physics features. Actions use BLE's
meanings through its safety layers, and an episode ends when the balloon fails. 5 seeds; best-2021 checkpoint. Scored on
ERA5 2021 validation under BLE's balloon: `train_transfer`'s validation panel (128 launches over the 12 records of 2021), physics1's path (`benchmark.fly_station_ble`,
whole-number day, σ 3.2). This is the same protocol as the two reference rows. 2022 was not opened.

| controller (all measured) | flown on | 2021 validation, hours of 48 (mean ± s.d., 5 seeds) | per seed |
|---|---|---|---|
| **setup C trained with BLE's balloon (this run)** | BLE's balloon | **15.50 ± 0.31** | 15.28, 15.69, 15.87, 15.57, 15.10 |
| setup C trained on the simple balloon (physics1) | BLE's balloon | 12.39 ± 0.24 | — |
| setup C trained on the simple balloon (physics1) | simple balloon | 14.97 ± 0.19 | — |

No balloon failed in any of the 640 flights (5 seeds × 128); the lowest battery reached was 106 Wh. Checkpoint selection during training
used the same panel but gave the sun the record's start time of day (a fractional day). On that reading the five best
checkpoints scored 15.53 ± 0.26 h. The 15.50 above re-scores them with physics1's whole-number day. The difference per seed
is −0.22 to +0.13 h. Training with BLE's balloon therefore recovers the 2.6 h lost by flying simple-balloon controllers on
BLE's balloon. It even ends 0.5 h above the simple balloon's own score. The last checkpoints scored 13.84–14.86 h, so
validation peaked before 40M transitions in 4 of 5 seeds.

## Part B · BalloonGym controllers flown inside unmodified BLE

BLE's generated suite, seeds 0–383, the same as blereal1 (`ble_real.md`). Each trained seed was flown once on every
seed. The metric is BLE's TWR50: steps within 50 km over steps flown. Pre-registered in the ledger before any of these
flights. Reading rule: *matches* BLE's controllers if the 5-seed mean is inside or above perciatelli44's interval
[31.7, 38.2]; *competitive* if at or above station_seeker's lower bound 28.5; otherwise report the gap. All values are
measured. The BLE controllers' code is cited and their rows were measured by blereal1.

| controller | TWR50 % inside BLE (mean ± s.d. over seeds [95 % bootstrap over flights]) | per seed | hours of 48 | ended early | reading |
|---|---|---|---|---|---|
| `perciatelli44` (BLE's shipped agent) | 34.9 [31.7, 38.2] | — | 16.8 | 0 % | — |
| `station_seeker` (BLE's shipped agent) | 31.7 [28.5, 34.9] | — | 15.2 | 0 % | — |
| `random` | 4.9 [4.2, 5.7] | — | 2.4 | 0 % | — |
| **A** · ERA5 `limited` + BLE's balloon (Part A's checkpoints) | 28.4 ± 1.3 [25.9, 31.1] | 27.8, 30.5, 28.8, 27.6, 27.5 | 13.6 | 0 % | gap −0.1 |
| **S** · ERA5 `limited`, simple balloon, no physics features | 28.1 ± 1.0 [25.3, 30.8] | 28.8, 27.4, 29.5, 27.1, 27.4 | 13.5 | 0 % | gap −0.4 |
| **B** · BLE-like (BLE's balloon, generated winds, BLE's conventions) | 25.4 ± 0.9 [23.2, 27.7] | 26.3, 24.0, 26.0, 25.8, 25.0 | 12.2 | 0 % | gap −3.1 |

Baseline intervals come from `ble_real.md`. `into_ble.py` resamples them itself (2,000 draws, seed 0) and gets [31.7, 37.9]
for perciatelli44 and [28.6, 34.9] for station_seeker. Neither changes a reading. BalloonGym rows' intervals resample flights
of the 5-seed mean per flight. Across 5,760 flights there were no early endings, power-outs, bursts or zero-pressure
events. Mean distance to the station: A 153 km, S 160 km, B 169 km, perciatelli44 144 km, station_seeker 177 km.

**Row B's held-out selection predicted its score.** Row B's checkpoints were chosen only on 128 held-out generated
patches (seeds 2,000,000–2,000,127; best 12.2–12.5 h of 48). Inside BLE they scored 12.2 h. Training on BLE-like weather
did not beat ERA5 training inside BLE. Within this budget, the measured gap to BLE's controllers is not explained by the
weather the policy trained on. The listed differences (BalloonGym's observation and network size, item 7 below) remain
candidates; untested.

**Row S with adapter v1 (earlier result, disclosed).** Row S was first scored with adapter v1, before the float32
rounding of positions was added: 28.1 ± 1.1 % [25.4, 30.8], per seed 28.9, 27.4, 29.6, 27.1, 27.4. All rows above use
adapter v2. Under v2, 98.9 % of S's 1,920 flights scored exactly as before; the largest per-flight change was 0.36.

## The adapter

`v2/scripts/intoble_adapter.py` (NumPy only, runs in BLE's Python 3.9 venv) is a subclass of BLE's
`agents.agent.Agent`, registered from `intoble_fly.py` (`agent_registry.REGISTRY["balloongym"]`); BLE's source is
untouched (commit `72082fe`, `speed1/ble-pip3`, the install blereal1 flew). Each step it rebuilds the observation
BalloonGym's `StationEnv` gives its policy (`station_env.observe`: altitude, bearing and squashed distance to the
station, last action, and the belief column — the forecast corrected by the latest 48 readings with the measured
kernel — on the policy's 18 levels; plus `physics.features` for policies trained with BLE's balloon) and runs the
trained network (`qrdqn.act`: arg max of the 51 quantiles' mean).

**What it reads from BLE, and nothing else.** From `arena.get_measurements()` (BLE's "what a controller may feasibly
use"): the balloon's x, y relative to the station, pressure, battery charge, superpressure, time elapsed, and the wind
measured at the balloon. BLE's own NOAA solar elevation at the balloon (`solar.solar_calculator`, as BLE's feature
constructor computes it) for day/night. The arena's forecast object (the one BLE's `PerciatelliFeatureConstructor` is
built on) at the balloon's x, y and time, on the policy's levels. Not read: the true wind anywhere but at the balloon,
BLE's noise model, future times, BLE's atmosphere object.

**Mapping.** Station at 0° N 180° E; x, y in km to degrees at 111.19 km/°; height = BLE's pressure through physics.py's
atmosphere (BalloonGym's, the midpoint of BLE's two lapse rates); level k of the column = the forecast at the pressure
of level k's height in that atmosphere; the forecast at the balloon = that column interpolated in height (as training
reads it); a reading = measured wind − forecast at the balloon, into the buffer by `station_env`'s rule (one every 6
steps, the latest 48). Positions rounded to float32 as BalloonGym holds them (adapter v2, see below). Actions:
BalloonGym UP 0 / STAY 1 / DOWN 2 → BLE `AltitudeControlCommand` UP 2 / STAY 1 / DOWN 0.

**Validation, before any scored flight (pre-registered gate: every group's max |difference| < 1e-3, and UP must raise the
balloon on most steps).** `intoble_fly.py validate` flies held-out seeds (≥ 1000, outside the suite). It logs every
input the adapter read and every observation it built. It also exports BLE's forecast on a 21 × 21 grid (±500 km, 0–60 h
every 6 h). `intoble_check.py` then rebuilds the observation with BalloonGym's own `station_env.observe` from those logs,
and the two are compared group by group.

- **Adapter v1** flew 4 flights: 1 smoke and simple-s1 on seeds 10001–10003. Worst difference 1.8e-4 (heading), so the gate passed.
  Row S was scored with it. Before rows A and B, the gate was re-run on interim B and A checkpoints. B's heading was off by
  1.3e-3 at 0.28 km from the station, which fails. Cause: BalloonGym holds positions in float32 (1.7 m at 180° E), and v1
  used float64.
- **Adapter v2** rounds lat, lon, altitude and hours to float32. It flew 9 flights (simple-s1, A-s4 interim, B-s2 interim ×
  seeds 10001–10003). Worst differences: altitude 6e-8, heading 2.1e-7, distance 1.2e-7, wind s.d. 3.8e-6, wind angle 6.6e-5,
  wind speed 1.7e-6, battery and superpressure 3e-8, day and last action 0. **The gate passed.**
- **Action meanings** on the 9 v2 flights:
  - BalloonGym UP (BLE 2) lowered pressure on average (−14 to −114 Pa per step), and the balloon rose on 65–100 % of those steps.
  - DOWN (BLE 0) raised pressure on average (+20 to +50 Pa), and the balloon rose on 0–23 % of those steps.
  - STAY changed pressure by −6 to +1 Pa on average.
- Unit tests: `v2/tests/test_intoble.py` checks that the adapter's NumPy observation equals `StationEnv`'s to within
  1e-4, at σ = 3.2 and 1.0.

## Every difference between BLE-like training and real BLE

Condition B ("BLE-like", `v2/scripts/intoble_train.py ble`) against BLE's own environment, item by item. **Same as
BLE:** the balloon model (physics.py, faithful to 12 m RMS altitude, physics.md), BLE's actions through its safety
layers, termination on balloon failure, 960 steps of 3 min, the start draw (200·Beta(1.2, 2) km at a uniform bearing,
pressure U[6,500 Pa, the 50,000-ft floor]), the date and time drawn U[2011, 2014] (it moves the sun only), BLE's
generator and weights for the winds, BLE's forecast convention (forecast = the VAE field, truth = it + BLE's simplex
noise), clamping of the wind outside the ±500 km box, the station at the box centre, and BLE's reward with its power
penalty.

**Different:**

1. **Fields.** 340 training patches (seeds 1,000,000–1,000,339), 325 of them flown per run, 128 launches each; BLE
   draws a new field every episode. Drawn by `transfer_ble.py` with jax 0.11 (BLE pins 0.3; same decoder weights).
   Disjoint from BLE's test by construction (fresh seeds; BLE's test fields come from keys split from
   `PRNGKey(0–383)`). Held-out selection patches: seeds 2,000,000–2,000,127.
2. **Noise between nodes.** BLE's simplex noise is stored at the 21 × 21 nodes, 6-h frames and 18 pressures and
   interpolated linearly in between: about 0.78 m/s s.d. halfway between nodes against BLE's continuous 1.07
   (TRANSFER_BLE.md, measured); beyond the box the stored noise is held at the edge, BLE's keeps varying.
3. **Vertical.** BLE's 10 pressures are resampled (linearly in pressure, BLE's own interpolation) to the 18 ERA5 level
   pressures, which are then placed at their heights in physics.py's atmosphere and read linearly in height; BLE reads
   linearly in pressure between its 10.
4. **Geometry.** A sphere (box at 0° N 180° E, 111.19 km/°) against BLE's flat plane; balloons read the wind every
   10-s substep (BLE: once per 3-min step).
5. **Sun and air.** Cooper's sun (up to 2.7° from BLE's NOAA, physics.md), station latitude 0° (BLE: U[−10°, 10°]); the
   atmosphere at the midpoint of BLE's two lapse rates (BLE draws a mix per episode), upwelling infrared fixed at
   250 W/m² (BLE samples it), float32, and the other physics.md differences.
6. **Reward's power term.** BLE reads the compressor power of the step's last substep; here the pump power at the
   pressure ratio at the end of the step (0 if the pump did not run).
7. **The agent (by design, not the environment).** BalloonGym's observation (18 levels, the measured day-old-ERA5
   kernel at σ = 1.0 m/s, the latest 48 readings) instead of BLE's (181 levels, BLE's GP); setup C (3 × 256) instead of
   BLE's 8 × 600; 40M transitions.

Rows A and S were trained on ERA5 (BalloonGym's persistence forecast, σ = 3.2 m/s, launches on the station, no BLE
start draw); inside BLE they meet BLE's generated winds, BLE's forecast convention and BLE's start offsets for the first
time. Row S also flew the kinematic balloon in training and is fed no physics features inside BLE.

## Compute and commands

All on lab compute, from `sacct -D` (every attempt, including preempted and failed ones), in `scores/gpu_hours.json`
(inside `into_ble.json`). Measured. GPUs were mixed lab cards, so wall times vary by node.

| item | compute |
|---|---|
| one row A controller (40M transitions incl. validation) | 2.09 GPU-h mean (1.73–2.64), 1 GPU |
| one row B controller | 1.92 GPU-h mean (1.51–2.49), 1 GPU; seed 1 also lost 0.5 GPU-h to two preemptions |
| perciatelli44 | "about 40 days of distributed training" (brief's line, said to be cited in `paper/related`; **not found there, unverified**). What we have instead: BLE's own trainer, timed on our hardware, extrapolates to 19.9 days for 40M transitions (`speed.md`, extrapolated) |
| all GPU (10 runs, 2 smokes, Part A scoring, losses) | 21.0 GPU-h (cap 40) |
| scoring inside BLE (4 rows × 1,920 flights, 1 core each, ~24–30 s per flight) plus gates | 67.8 CPU core-h (cap 250) |

Commands (cluster folder `/share/dean/sps252/balloongym-transfer/intoble1/`, frozen code in `code/`):

    sbatch --array=1-5 code/train.sh era5          # Part A training (v2/scripts/intoble_train.py era5)
    sbatch --array=1-5 code/train.sh ble           # Part B training (intoble_train.py ble)
    sbatch code/score_a.sh                         # Part A, 2021 under BLE's balloon (intoble_score_a.py)
    code/submit_rows.sh era5 era5_ble; code/submit_rows.sh ble ble_like   # rows A, B inside BLE (intoble_fly.py score)
    sbatch --array=1-120 code/fly.sh $PWD/tasks/simple2.txt                # row S, adapter v2
    python code/scripts/intoble_cost.py scores/gpu_hours.json
    python paper/benchmark/into_ble.py gather into_ble.json .  # then locally: python paper/benchmark/into_ble.py
