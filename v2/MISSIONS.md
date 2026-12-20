# Area coverage and targeted observation (pilot)

Two fleet missions besides station keeping. This is a runnable pilot: a scorer, the simulator's dynamics, and
drifting compared with one simple steering rule. **Nothing is trained, and nothing here shows that anything
transfers between winds.**

## The missions

Both happen in a disk (500 km radius) whose centre is drawn near the equator. Four balloons launch on a ring
inside it and fly 48 h. Neither score rewards getting anywhere, so neither is point-to-point navigation.

| mission | headline score | also reported |
|---|---|---|
| area coverage | share of the region under at least one footprint (100 km), averaged over time; overlap counts once | `ever_covered`, `overlap` |
| targeted observation | share of (site, time window) slots observed (within 50 km); a slot counts once; 8 sites, open 6 h in every 12 h | `visits`, `sites_seen` |

- **drift:** holds its launch altitude (with `--physics ble`, commands stay).
- **steer:** every hour, one greedy pass over the fleet. Each balloon picks the target altitude (stay, or one of 6
  across the band) whose predicted 12 h track adds the most to the score, given the others' choices. It predicts
  with the persistence forecast (the truth 24 h earlier) and flies in the true wind. A small pull toward the
  region or toward open sites only breaks ties.

Both controllers fly the same launches, sites and windows for each seed. The summary gives the paired difference
with a 95% bootstrap interval over launches.

## Explicit launches

Every part of a launch is drawn from its seed unless `PilotConfig` fixes it. A fixed part replaces only itself:
the seed still draws the rest exactly as by default, so defaults and published scores are unchanged.

| setting | type, default | meaning |
|---|---|---|
| `centre` | `(lat, lon)`, `None` | the region's centre; `None` draws it in `lat_min`..`lat_max` |
| `formation` | `str`, `"ring"` | `"ring"` (`spread_km` about `launch_centre`), `"colocated"` (every balloon on `launch_centre`), `"explicit"` (`launch`) |
| `launch_centre` | `(lat, lon)`, `None` | the point a ring or colocated fleet launches about; `None` is the region's centre |
| `launch` | `((lat, lon, altitude_km), ...)`, `()` | with `formation="explicit"`: one per balloon |
| `launch_hours` | `float`, `None` | the start on the record's hour axis; `None` draws it |
| `launch_utc`, `record_utc` | `str`, `""` | or the start in UTC (ISO 8601) with the record's hour 0 (`launches.hour_zero`) |
| `sites` | `((lat, lon), ...)`, `()` | `n_sites` explicit sites |
| `windows` | `((open, close), ...)`, `()` | hours after launch, shared by every site; or one such tuple per site (each site the same number) |

```python
cfg = PilotConfig(n_balloons=2, centre=(0.0, 30.0), formation="explicit", launch=((0.5, 29.0, 16.0), (-0.5, 31.0, 18.0)),
                  launch_utc="2022-07-05T06:00", record_utc="2022-06-30T00:00", n_sites=1, sites=((0.0, 30.0),),
                  windows=((0.0, 2.0), (12.0, 14.0)))
```

Each is checked when launches are drawn: points inside the record (a regional record's longitudes too), the whole
region inside it, altitudes inside the band, 24 h of history before the start and the episode plus 12 h after it,
lengths that match `n_balloons` and `n_sites`, and no ambiguous pair (positions with a ring, a launch centre with
explicit positions, both `launch_hours` and `launch_utc`). Longitudes are read modulo 360. A `Wind` carries no time
origin, so a UTC start needs `record_utc`. Lists are stored as tuples, so a configuration stays hashable.
On `scripts/mission_pilot.py` each is a flag taking a Python literal, e.g. `--centre "(0, 30)" --formation colocated`.

## Run

```bash
cd v2
pip install -e ".[dev]"            # add ",records" to build ERA5 records
python -m pytest tests/test_mission_scores.py
python scripts/mission_pilot.py --wind synthetic --seeds 0-7
```

Real ERA5, on the tropical records station keeping uses (`$BALLOONGYM_RECORDS`, else `~/balloon-records`):

```bash
python scripts/make_record.py --month 2022-07          # builds the test month
python scripts/mission_pilot.py --wind test --seeds 0-31 --out results/missions_test.json
python scripts/mission_pilot.py --wind /path/to/record.npz --seeds 0-31
```

A record must span at least 24 h + the episode + 12 h, so the forecast has history.

## Assumptions

All are flags (`--help` lists them), and all defaults are choices made for this pilot, not benchmark decisions:
region, footprint, grid cell, fleet size and launch spread, site count, window period and length, launch latitude
band, climb rate (1.1 km per 3 h), flight step, decision interval, lookahead, candidate altitudes, the tie-break,
physics. `--planner-wind truth` lets steer see the true wind: a diagnostic for how much the forecast costs, not a
baseline.

## What the runs so far show (2026-12-14)

Measured, synthetic wind, 8 launches, default settings (paired difference, steer minus drift):

| mission | drift | steer | difference [95%] | steer seeing the truth |
|---|---|---|---|---|
| area coverage | 0.058 | 0.116 | +0.058 [+0.027, +0.087] | 0.141 |
| targeted observation | 0.031 | 0.102 | +0.070 [+0.039, +0.102] | 0.301 |

This shows that the pipeline runs and that altitude control matters on this made-up field. It says nothing about
real weather. On real ERA5 only a one-launch load check was run (July 2021 global record, 6 levels, 3-hourly);
one launch is not a result.

## Information, vehicle and energy settings

All on `missions.Mission` and all opt-in: with the defaults the environment's observations, rewards and metrics
are bit-identical to before they existed (`tests/test_information.py` checks against outputs recorded first).

| setting | default | meaning |
|---|---|---|
| `sharing` | `"fleet"` | readings that correct a balloon's forecast: `"fleet"` every balloon's, `"own"` its own, `"none"` forecast only (its latest-reading feature is zeroed too) |
| `latency_hours` | `0` | with `"fleet"`: another balloon's reading is usable this long after it was taken; a balloon's own at once |
| `measure_minutes` | `None` | every balloon reads truth minus forecast each this many minutes of flight, along the flown track (a whole number of `step_minutes`; shorter or longer than the decision interval). `None`: one reading at each decision |
| `forecast` | `"given"` | the forecast controllers see: `"given"` is `wind.earlier`, `"truth"` a perfect forecast (a diagnostic of what the forecast costs, not a baseline) |
| `energy_weight` | `0` | BLE only: the reward minus this per Wh the fleet's pumps draw, in headline-score units per Wh (1e-4 charges 1,000 Wh as 0.1 of the score). The headline score is untouched; `return` carries the charge |
| `soc_floor` | `0` | BLE only: no pumping while a balloon's battery is below this fraction of its capacity (DOWN held to STAY before BLE's safety layers) |
| `start_soc` | `None` | BLE only: the battery at launch as a fraction of capacity; `None` is BLE's 95% |

Permissions are enforced before any policy input is built. Every reading in the fleet's ring buffer records who took
it and when; for each balloon the permitted ones are gathered to the front of its own copy of the buffer, so the
corrected-forecast column (`station_env._column`, unchanged) never sees the rest. `"own"` keeps the same buffer, so
a balloon conditions on its own readings among the fleet's latest `memory`. Positions of the other balloons stay in
every observation: `sharing` governs wind readings, not where the fleet is.

**A user forecast.** `wind.with_forecast(wind, forecast)` keeps the physical wind and swaps what every controller
sees (fleet environment, steer, PPO training, station keeping, MPC): a `WindField`, a record's arrays on their own
grid (`u`, `v`, `hours`, `altitude_km`, `latitude`, `longitude`), `"truth"`, or a number of hours (persistence at
that age, e.g. `12.0`). It must have the truth's altitude levels and cover the truth's hours, latitudes and
longitudes. A record that carries `forecast_u`, `forecast_v` already brings its own (`wind.from_arrays`, `load`).

**BLE's balloon in the fleet environment.** `PilotConfig(physics="ble")` now works in `make_env`, so in PPO training,
`make_evaluate`, `flights` and `benchmark.evaluate`. Each hour's climb rate is flown by the tracker
(`physics.climb_metered`) every 3 min step toward where the kinematic balloon would be (the block's start altitude
plus rate times the time flown, inside the record's levels), with steer's 50 m dead band, so a balloon asked to hold
floats without pumping until it strays. BLE's safety layers apply each 10 s substep. The observation appends
`physics.FEATURES` (battery, superpressure over its limit, daylight). A balloon whose control ends (burst, zero
pressure, flat battery) drifts at its last height to the end; nothing is cut short.

**Energy metrics** (BLE only; environment metrics, `flights` and `benchmark.evaluate` per launch): `pump_wh` and
`battery_change_wh` per balloon, averaged over the fleet; `min_soc`, the lowest charge any balloon reached;
`failed`, balloons whose control ended; `failed_hours` and `paused_hours`, balloon-hours failed and with BLE's
power layer holding the pump off. Station keeping's BLE policy evaluation also reports `pump_wh` and
`battery_change_wh`.

### What flies what (exercised end to end in the tests)

| task | vehicle | drift / coast | steer | MPC | QR-DQN | PPO | your policy |
|---|---|---|---|---|---|---|---|
| station keeping | kinematic | yes | n/a | yes | yes | yes | yes |
| station keeping | BLE | yes | n/a | not tested here (flies through `physics.fly`, plans kinematic) | trained with `station_env.ble_fns`; built-in evaluator refuses, score it as a policy | not tested | yes |
| area coverage, targeted observation | kinematic | yes | yes | no | no | yes (fleet PPO) | yes |
| area coverage, targeted observation | BLE | yes | yes (plans kinematic) | no | no | yes (fleet PPO) | yes |

Which settings reach which fleet controller: drift reads nothing, so only `soc_floor` and `start_soc` change it.
Steer plans in `forecast` but takes no readings, so `sharing`, `latency_hours` and `measure_minutes` do not change
it. PPO and your policy see all of them. `energy_weight` changes only the environment's reward.

**Refused, with an error:** `energy_weight`, `soc_floor` or `start_soc` with the kinematic balloon (no battery);
`latency_hours` with `sharing` other than `"fleet"`; `measure_minutes` that is not a whole number of flight steps.

## Limits

- No Gymnasium registration for these missions yet (the JAX environment is `missions.make_env`, trained by `train.train_fleet`).
- Steer does not correct the forecast with the balloons' readings (no GP belief), and is greedy: not an MPC, not
  a ceiling.
- A footprint is a disk on the ground, the same at every altitude. No cloud, daylight, sensor or downlink model.
- Sites and windows are random unless set (`sites`, `windows`), not real events.
- Balloons are held inside the record's edges, as in the simulator.
- With BLE's balloon, steer still predicts with the kinematic balloon. BLE's balloon in the fleet missions is
  tested on 4 to 6 h synthetic episodes (`tests/test_fleet_ble.py`, including a depleted battery and a sunset), not on
  ERA5, and no controller has been tuned for it.
- Failed balloons keep reading and sharing the wind (the readings model no sensor or radio power).
