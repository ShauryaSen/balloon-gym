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

## Limits

- No Gymnasium or JAX environment, reward or RL training for these missions yet.
- Steer does not correct the forecast with the balloons' readings (no GP belief), and is greedy: not an MPC, not
  a ceiling.
- A footprint is a disk on the ground, the same at every altitude. No cloud, daylight, sensor or downlink model.
- Sites and windows are random, not real events.
- Balloons are held inside the record's edges, as in the simulator.
- With `--physics ble`, steer still predicts with the kinematic balloon. BLE's balloon has only a 2 h smoke test.
