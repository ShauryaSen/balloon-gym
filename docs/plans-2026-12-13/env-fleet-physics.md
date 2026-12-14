# Environment plan: fleet station keeping and BLE-matched physics (2026-12-13)

Workstream: Rohan's two items from the spec (Dec 10 split), now Shaurya's. Code: balloongym `benchmark-plan`,
worktree `~/Dev/balloongym/v2` (commit 3fa87ae). BLE source read at `~/Dev/balloon-learning-environment` (72082fe).
Labels: **cited** (link or file), **measured** (a run, named), **assumed** (my judgement).

## Decisions for Shaurya (recommendation first)

| # | Decision | Recommendation | Why |
|---|---|---|---|
| E1 | Physics level for the transfer runs that start Dec 14 | **"ble_lite" (BLE's climb rates + battery, solar, day-night, power safety layer) behind a flag, landed by Dec 14 evening; if its tests are not green by then, run transfer on today's kinematic model and list power as a limitation.** Full superpressure port (E1c) after Dec 21. | Every transfer row must use one physics; changing it mid-run means rerunning. ble_lite is about one day; the full port is 2-3 days plus validation. |
| E2 | Climb rate | **Match BLE: about 1 km/h up and down (measured below), not today's 1.1 km per 3 h.** | Ours is ~3x slower than BLE's balloon (measured). A reviewer comparing with BLE/FOMPC will ask. It changes MPC and QR-DQN numbers, so the earlier fidelity results stay labelled "old balloon". |
| E3 | Fleet score | **Headline: fleet TWR50 = fraction of steps with at least one balloon within 50 km. Also report per-balloon mean TWR50.** | "At least one" is what a service operator needs (Loon's coverage logic: assumed, not verified in a source). Per-balloon mean is Haroon & Schuler's team TWR (cited). Both are already almost computed by `fleet.fly`. |
| E4 | Belief arms | **Shared belief + joint plan, and private belief + independent plans.** Add shared belief + independent plans only if cheap (it is: ~1 h). | The pair isolates "sharing readings"; the third arm splits sharing information from coordinating. |
| E5 | Fleet size | **N = 1, 2, 4**, launched on a 25 km ring round the station (inside 50 km). | Spec fleets are 4; N = 1 anchors to the single-balloon task. Today's default ring is 150 km, outside the radius. |
| E6 | Fleet RL | **QR-DQN zero-shot per balloon (the single-balloon policy on each balloon, belief fed by the fleet's readings), evaluation only.** Training a fleet-aware QR-DQN is a stretch after Dec 17. | No new training; tests whether shared readings help a policy that never saw a fleet. |
| E7 | Day-night clock for generator records | **Each record carries `start_time` (UTC); the generator export writes the timestamp it conditioned on.** | Solar power needs absolute UTC time and longitude. ERA5 records already carry `start_time` (`era5.cut`); generator export must too (coordinate with the export workstream). |

## 1. What exists vs what is missing

**Exists (read in code)**
- `sim/fleet.py`: N balloons, one shared `Readings`, joint MPC (`fleet.mpc`), objective `"station"` (cost = nearest
  balloon's distance outside the radius), `FleetFlight.covered_fraction` (fraction of moves with any balloon inside).
- `benchmark.evaluate` flies any controller through `fleet.fly`; for station keeping MPC uses `KernelBelief`
  (measured kernel) with all fleet readings.
- `env.StationEnv` wraps `sim/station_env.py`: one balloon, 3-min steps, BLE features without power, BLE reward
  without its power penalty, 48-slot reading ring.
- Physics (`sim/dynamics.step`): kinematic. Drift with the wind (Euler), altitude += climb, symmetric cap
  `climb_cap_km` = 1.1 km per 3 h (station: 0.018 km per 3-min step), clipped to the record's levels. No power,
  battery, solar, thermal or superpressure. DESIGN 2.2 and README "Limitations" say both items are missing.

**Missing / broken**
1. `tasks.make_task` refuses `n_balloons != 1` for station keeping.
2. **Bug (found reading code):** `KernelBelief._thinned` takes every 6th reading of the interleaved fleet buffer
   (`readings[::6]`). With N balloons adding one reading each per move, N = 2 keeps only balloon 0's readings, N = 4
   only balloons 0 and 2. The "shared" belief is not shared for station fleets. Must thin by time, not by index.
3. Fleet ring `spread_km = 150` > 50 km radius: fleet starts with all but balloon 0 outside.
4. No per-balloon TWR column; no private-belief controller; no fleet station JAX/Gym env; no fleet obs features.
5. No power model, no day-night clock (`WindField` has no absolute time), BLE's 9 power/solar features absent.

## 2. BLE's physics and observation (read from source)

`env/balloon/balloon.py::_simulate_step_internal`, 10 s inner stride, 18 per 3-min action (cited, file):
1. x, y += wind × dt.
2. Vertical: steady-state buoyancy/drag gives dh/dt = ±sqrt(2|ρV − m|g / (ρ C_d V^(2/3))), mapped to dp/dt via the
   standard atmosphere (with sampled lapse rates).
3. Ambient T from the atmosphere; internal T from `thermal.py` (solar, IR).
4. Superpressure and volume from gas law + linear envelope; BURST above 2380 Pa, ZEROPRESSURE at <= 0 (terminal).
5. ACS: UP vents ballonet air through a 4 cm valve (no power); DOWN runs the compressor at
   `acs.get_most_efficient_power(pressure_ratio)` (100-400 W table) with an efficiency table → mass flow.
6. Battery 3058.56 Wh (starts 95%), hotel 120.4 W day / 183.7 W night, + ACS power; solar 210 W × attenuation ×
   (4 panels at 35°, 2 at 65°, with balloon shadow); day = solar elevation > −4.242°. OUT_OF_POWER at 0 Wh (terminal).
Safety layers remap the action: power (block DOWN at night if projected SOC at sunrise+30 min < 0.025, resume above
0.05), envelope (superpressure), altitude (floor). Reward: Perciatelli (1 inside 50 km, else 0.4·2^(−(d−50)/100)),
times 0.95 − 0.3·scale(acs_power, 100–300 W) when DOWN and no excess energy.
Observation (`features.py`): 16 ambient [pressure, battery SOC, solar elevation, sin/cos solar cycle, sin/cos
heading, distance, last command ×3, navigation paused / not paused, excess energy, ACS power to use, pressure
ratio] + 3 per pressure level (uncertainty, bearing, magnitude). Our station obs has 7 of the 16.

Pasetsky et al. re-implemented this in JAX (18 × 10 s substeps), relaxed actions to u = tanh(ũ/2), used a
piecewise-linear ACS surrogate with power ≈ 195·(−u) W, a battery penalty below ~10% and zeroed action below 0.025
in the planner, and report power-safety violations (cited, [arXiv 2511.07761](https://arxiv.org/html/2511.07761)).

**Measured today** (BLE's own `_simulate_step_internal`, run with stubs for s2sphere/gin/transitions and a
RegularGridInterpolator shim for scipy's removed `interp2d`; script
`/private/tmp/claude-501/s/839936378763/scratchpad/blemeasure/measure.py`; one atmosphere, equator, July, no wind):
- UP: +0.6 to +0.8 km in the first 30 min, ~1.0-1.1 km/h until the ceiling (~6200 Pa).
- DOWN: −0.46 to −0.6 km in 30 min, ~1.0-1.2 km/h in the first hours, slowing to ~0.6-0.75 km/h deeper, 100-230 W.
- Ours: 0.37 km/h both ways. **BLE's balloon moves ~3x faster vertically.**
- Night (from 18:30 UTC at 0° lon): STAY drains ~184 Wh/h (2814 → 977 Wh over 10 h); continuous DOWN drains
  ~290-330 Wh/h and, with the safety layers off, hit ZEROPRESSURE at 9.4 h. So at night the budget allows roughly
  4-6 h of DOWN; by day the battery stays full.
One seed, one atmosphere: the rates are indicative (spread across BLE's sampled atmospheres not measured).

## 3. Design

### 3a. Fleet station keeping
- **Task:** `make_task("station_keeping", n_balloons=N)`; `spread_km=25` for station; balloon 0 on the station.
- **Score (E3):** `value` = fleet TWR50 (`covered_fraction`, any balloon within 50 km, per 3-min step). Extra
  column `balloon_twr50` = mean over balloons of each one's fraction inside. Raw TWR50, no normalisation.
- **Shared belief:** one reading buffer for the fleet, thinned per balloon by time (every 6th move of each balloon),
  so a 4-balloon fleet keeps 4 × 160 readings over 2 days → Cholesky of 640 (fine; 14 h window cuts it further if
  `window_hours` is applied to readings too: check).
- **Private belief:** N independent controllers, each `fleet.mpc` on a one-balloon mission with its own readings,
  objective `"station"` for itself. Zero communication.
- **Shared + independent:** one buffer, N one-balloon plans (each balloon minimises its own distance).
- **RL env (`StationFleetEnv`):** vmap of `station_env.env_step` over N balloons; reading ring holds `memory × N`
  slots fed by every balloon (shared) or N separate rings (private). Per-balloon observation = BLE features +
  3 fleet features (any teammate inside the radius; offset to nearest teammate, squashed). Team reward per step =
  BLE reward of the best-placed balloon (matches the fleet score; per-balloon reward as an option).
  Gym: obs (N, obs_size), action `MultiDiscrete([3]*N)`; N = 1 stays flat/Discrete(3), so StationKeeping-v0 is unchanged.

### 3b. Physics, three levels (`BalloonConfig.physics`)
- `"kinematic"` (today; default kept for the fidelity results).
- `"ble_lite"` (E1, recommended): kinematic drift; altitude moves at BLE's rates, `up_km_per_h` /
  `down_km_per_h` (from §2, a pressure-dependent descent rate if a 3-point fit is cheap, else constants 1.0 / 0.8);
  `PowerState(battery_wh, paused)` with BLE's loads, solar power (BLE's NOAA solar formula and panel model ported to
  JAX: pure math), DOWN power from the Pasetsky surrogate (≈195 W at full descent) or BLE's 100-230 W range, BLE's
  power safety layer (sunrise time computed in closed form from the hour angle at −4.242°), OUT_OF_POWER terminal.
  Observation adds battery SOC, solar elevation, sin/cos solar cycle, navigation paused / not paused, excess energy,
  descent cost → 15 ambient (pressure ratio dropped: no superpressure state). Reward gets BLE's power penalty.
- `"ble"` (full port, after Dec 21): mols air, thermal, superpressure, burst/zeropressure, envelope and altitude
  safety layers, 10 s substeps. Pasetsky's JAX port shows it is feasible (cited); validate against BLE trajectories.

How each piece plugs in under ble_lite:
- **Dynamics:** `dynamics.step` maps climb sign to the asymmetric cap: climb ∈ [−down·dt, +up·dt]. Planners keep
  a ∈ [−1, 1]; `climb = a·up·dt if a > 0 else a·down·dt` (piecewise linear, differentiable a.e.).
- **Power is outside `State`** (lat, lon, altitude, hours is used by every planner and rollout). `PowerState` is
  carried by `station_env.EnvState`, `fleet.fly`'s scan carry and `StationFleetEnv`; the safety layer overrides
  DOWN → STAY after the controller acts, as BLE does. MPC plans power-unaware by default; option: Pasetsky's soft
  battery penalty in `fleet.expected_cost` (needs power in the rollout: a second scan, ~2 h extra; not for Dec 17).
- **QR-DQN:** obs size changes (`obs_size` reads `N_AMBIENT`), so policies trained on kinematic do not load on
  ble_lite; retrain per physics. MPC needs no retraining.
- **Fleet:** each balloon has its own `PowerState`; vmapped.
- **Clock:** `Wind` gains `start_unix_hours` from the record's `start_time`; solar uses `start + state.hours`.

## 4. Files and functions (all in `~/Dev/balloongym/v2`; nothing in `~/Dev/balloon-sim` or Unicorn `~/balloon-sim`)

| File | Change |
|---|---|
| `balloongym/tasks.py` | allow `n_balloons > 1` for station keeping; `spread_km=25`; `physics=` passthrough |
| `balloongym/sim/belief.py` | `KernelBelief._thinned`: thin per balloon by time (needs N; add `n_balloons` field) |
| `balloongym/sim/fleet.py` | `mpc_private(...)`, `mpc_independent(...)`; `FleetFlight.balloon_twr50`; `fleet_row` column; `fly` carries `PowerState` and applies the safety layer when `balloon.physics != "kinematic"` |
| `balloongym/sim/config.py` | `BalloonConfig.physics`, `up_km_per_h`, `down_km_per_h`, `PowerConfig` (BLE constants) |
| `balloongym/sim/dynamics.py` | asymmetric climb cap; helper `climb_from_action(balloon, a)` used by planner, fleet, rl, station_env |
| `balloongym/sim/planner.py`, `fleet.py` (`_fly_plan`, `plan`), `rl.py` | use `climb_from_action` instead of `climb_cap_km * a` |
| `balloongym/sim/power.py` (new) | `solar_elevation(lat, lon, unix_hours)`, `solar_power(el, pressure_pa)`, `load_w(is_day, acs_w)`, `power_step(...)`, `safety_action(...)`, `hours_to_sunrise(...)` |
| `balloongym/sim/station_env.py` | `EnvState.power`; power features when enabled; BLE power penalty; out-of-power end |
| `balloongym/env.py` | `StationFleetEnv` (reset/step, shared or private ring); `make_env` routes station N>1 |
| `balloongym/gym_env.py`, `__init__.py` | fleet station spaces; register `StationKeepingFleet-v0` (N = 4) |
| `balloongym/wind.py` | `Wind.start_unix_hours` from `start_time` (synthetic records: a fixed date) |
| `balloongym/benchmark.py` | controllers `mpc_private`, `mpc_independent`, `qrdqn` per balloon on fleets; `balloon_twr50` in `evaluate` output |
| `scripts/measure_ble_rates.py` (new) | the BLE rate/battery measurement above, kept for the appendix |
| `DESIGN.md`, `README.md` | replace 2.2 and the kinematic limitation; document E1-E7 |

## 5. Tests to add (`tests/test_balloongym.py`, `tests/sim/`)
1. N = 1 fleet station env equals `StationEnv` step for step (obs, reward, positions).
2. Shared belief at N = 2 conditions on both balloons' readings (posterior at balloon 1's spot moves after its reading)
   — the regression test for the thinning bug.
3. Private belief: balloon 0's belief ignores balloon 1's readings.
4. Fleet TWR50 >= max per-balloon TWR50 >= per-balloon mean, per flight.
5. Coast fleet N = 4 is no worse than coast N = 1 on fleet TWR50 for the same seeds (balloon 0 identical).
6. Power: battery constant-full at noon on the equator under STAY; drops ~184 Wh/h at night (vs BLE numbers above,
   tolerance 5%); DOWN blocked when projected SOC < 0.025 and resumed above 0.05; solar elevation vs BLE's
   `solar_calculator` on 20 random (lat, lon, time) points to 0.1°.
7. Climb rates: 1 h of UP/DOWN moves the balloon `up_km_per_h` / `down_km_per_h`, clipped at the band.
8. `physics="kinematic"` reproduces every existing test unchanged (the fidelity results stay reproducible).
9. Gymnasium `check_env` on `StationKeepingFleet-v0`; jit + vmap over 64 envs runs.

## 6. Compute (Unicorn `dean`)
- Station MPC, one balloon: 16-30 s per flight on the GPU with normalised descent (measured,
  `balloon-sim/docs/dry-run-station-2026-11-17.md`). Joint N = 4 plans 4x the variables: ~1-2 min per flight (assumed).
- Fleet grid: 3 belief arms × N ∈ {1, 2, 4} × 32 seeds × 5 wind sources ≈ 1,440 flights ≈ 15-30 GPU-h (assumed);
  N = 1 rows are shared across arms. Fits the 3090 plus spare Ada time over Dec 15-16; cut to 2 wind sources
  (ERA5 test, generator) if the Ada GPUs stay busy with cBottle.
- QR-DQN retrain on ble_lite: same cost as the current QR-DQN recipe per seed (not re-measured); only needed if RL is in
  the transfer table (paper plan P3).
- Power model adds a few scalar ops per step: negligible (assumed).

## 7. Effort (hours, focused work)
| Piece | h |
|---|---|
| Thinning fix + test | 1.5 |
| Station fleet task, ring, per-balloon TWR, private and independent controllers, benchmark wiring | 4 |
| `StationFleetEnv` (JAX) + Gym registration + tests | 5 |
| QR-DQN zero-shot per balloon on fleets | 1.5 |
| Climb rates (asymmetric cap through planner, rl, station_env) + tests | 3 |
| `power.py` (solar, loads, safety layer) + station_env/fleet.fly wiring + features + reward + tests | 8 |
| Clock in records (`start_unix_hours`) | 1 |
| Docs (DESIGN, README) | 1.5 |
| **Total for Dec 17 (fleet + ble_lite)** | **~25** |
| Stretch: fleet-aware QR-DQN training | 6 + GPU |
| Stretch: full `"ble"` port + validation vs BLE | 16-24 |

25 h is more than one person has between now and the Dec 14-16 transfer runs alongside the generator work.
Order if time runs short: thinning fix → fleet task + scoring + MPC arms (the fleet result) → climb rates →
power. The JAX/Gym fleet env and power are what the repo needs; the paper's fleet result needs only MPC arms.

## 8. Risks
- **Physics change invalidates comparisons.** Earlier fidelity and QR-DQN results are on the old balloon; mixing
  them with ble_lite rows in one table would be wrong. Mitigation: `physics` recorded in every row; old results
  labelled.
- **Faster climbs may change the story.** With 3x faster climbs, station keeping gets easier and the gap between wind
  sources may shrink or grow (unknown). Run MPC coast/truth/persistence on ble_lite first (1 h) as a check.
- **Generator records without a real UTC time** break the day-night cycle (E7).
- **Joint MPC at N = 4 may optimise worse** (4x variables, same 100 iterations): if fleet N = 4 joint < independent,
  that is an optimiser artefact, not a belief result. Check iterations at N = 4 on a few seeds.
- **Rates from one BLE atmosphere at the equator** (measured once); BLE samples lapse rates per episode, so its rates
  vary. Report as indicative.
- **Ada GPUs shared** with cBottle tests: fleet runs may queue.
- **Loon's fleet metric is not verified in a source** (E3 "at least one balloon" is assumed to match Loon's practice);
  Haroon & Schuler score per-agent average TWR over a 150 km region, separation, and area coverage (cited,
  [arXiv 2510.03823](https://arxiv.org/html/2510.03823)); no paper found scores a station-keeping fleet at one point.
