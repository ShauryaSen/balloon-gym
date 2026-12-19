# Targeted observation by site distance · targetdistance1 (Dec 17)

Status: implemented, submitted on Unicorn. No learned policy from this run has been scored on 2022 yet. Weather is
historical ERA5 reanalysis (validation and test) or matched2's training patches (BLE generative winds, calibrated
cBottle). None of it is real flight.

## Question

How does a learned fleet's chance of observing a site depend on how far that site is from the nearest balloon at
launch, and does that differ between a controller trained on BLE's winds and one trained on calibrated cBottle's,
under matched2's matched patches and forecast error? Site distances are those the task draws (sites uniform in the
500 km disk, balloons on a 250 km ring). Nothing about the task changes.

## Design (fixed before any full run)

- **Task: fleet3's targeted observation, unchanged.** 4 balloons on a 250 km ring, 8 sites uniform in a 500 km disk,
  each open 6 h in every 12 h, a hit within 50 km, 48 h, hourly climb-rate decisions (cap 1.1 km per 3 h), 3 min
  Euler steps. The observation and belief are the same, with the measured kernel at 3.2 m/s and 48 shared readings.
- **Training weather: matched2's records** (`matched2/records/matched.npz`, data sha256 `679da3ef…`, error sha256
  `c5ff67d0…`). Two arms: `ble` and `cbottle_calibrated`. Each has the same 324 patches (1,000 km box, 21 × 21 nodes,
  18 levels, hours 0–48), and the forecast is truth − e with the same e per patch index in both arms.
- **Training launches.** Patch p carries seeds 100,000 + 128 p + j for j < 128. A seed's launch is `mission_pilot.draw`'s
  for that seed: the same random stream gives the ring bearing, altitudes, site offsets and windows. The region is
  centred on the patch centre and starts at hour 0, as the patch has no other hours. Each PPO iteration flies 64
  episodes. They take the next 64 patches of a shuffled cycle over all 324, one random launch each. The order depends
  only on the seed, so both arms see the same patches, launches and error draws in the same order.
- **Finite patches. No wind is read outside a box.** If a balloon's next 3 min step would reach the box edge, the
  balloon is retired. It stays at its last position inside the box, still takes readings there, its action has no
  effect and it cannot hit a site. The other balloons fly on, so every episode lasts 48 h and the episode's return
  equals the in-box visit fraction. Both arms use the same rule. Every iteration logs its retired share, the share of
  episodes with any retirement and the median exit hour (`curve.jsonl`). Per-patch totals go to `boundary.json`. A
  pre-training drift check on all patches of both arms goes to `scores/boundary-drift.json`.
- **Learner, budget, checkpoint: fleet3's.** `transfer_fleet_train`'s PPO update (FLEET_RL, untuned), 2,000
  iterations × 64 fleet episodes. The 128 ERA5 2021 validation launches are flown in fleet3's global environment
  (24 h persistence forecast, no box) every 50 iterations. `params_best` is the best 2021 visit fraction. Five seeds
  (1–5) per arm.
- **Test: 2022, once.** The 384 ERA5 2022 launches of station keeping's manifest (fleet3's test), global and unboxed.
  They are scored once, after all 10 runs finish (dependent job). Nothing is selected or tuned on 2022.
- **References, not arms.** Drift, steer and fleet3's five ERA5-archive policies are scored per site on the same 2021
  and 2022 launches. Their 2022 aggregates are already in fleet_baselines.md. The scorer must reproduce fleet3's rows
  launch by launch (gate below).
- **Budget.** Lab only, at most 18 GPU-hours and 16 CPU core-hours, at most 2 GPUs at once. Expected about 1.2 h per
  GPU job (fleet3 targets: 5 seeds on one Ada in 68 min), so about 3 GPU-hours in all.

## Where things are (Unicorn)

- Code: `~/balloongym-transfer/targetdistance1` = fleet3's snapshot (balloongym, scripts, tests) plus
  `scripts/target_distance*.py|sh` and `tests/test_target_distance.py`. `SHA256SUMS` inside.
- Runs: `/share/dean/sps252/balloongym-transfer/targetdistance1/runs/full-SOURCE-sSEED-JOB-rN/` (`manifest.json`,
  `curve.jsonl`, `boundary.json`, `params_best.npz`, `params_last.npz`, `trained.json`).
- Rows: `…/targetdistance1/scores/` (symlinked as `scores/` in the snapshot).

## Output schema (one JSON line per controller × launch × site; `schema: 1`)

Files: `valid2021-reference.jsonl` and `test2022-reference.jsonl` (drift, steer, archive-s1..5), and
`valid2021-learned.jsonl` and `test2022-learned.jsonl` (ble-s1..5, cbottle_calibrated-s1..5). The scorer refuses to
overwrite them, and they are made read-only after scoring.

| field | meaning |
|---|---|
| `schema` | 1 |
| `split` | `valid2021` (128 launches) or `test2022` (384) |
| `controller` | `drift`, `steer`, `archive-sN`, `ble-sN`, `cbottle_calibrated-sN` |
| `kind` | `baseline` or `learned` |
| `source`, `seed` | training source (`ble`, `cbottle_calibrated`, `archive`) and seed; null for baselines |
| `experiment` | `targetdistance1` or `fleet3` (learned only) |
| `params` | checkpoint path (`params_best.npz`); null for baselines |
| `file`, `year`, `month` | weather record and its month |
| `launch`, `launch_seed` | launch index within the record, and its seed (test: 32 (m−1) + i) |
| `start_hours`, `start_time` | launch hour in the record; UTC launch time (test only, null for 2021) |
| `region_lat`, `region_lon` | region centre |
| `site`, `site_lat`, `site_lon` | site index 0–7 and position |
| `site_centre_km` | site's distance from the region centre (≤ 500) |
| `nearest_start_km`, `nearest_start_balloon` | great-circle distance from the site to the nearest balloon at launch, and that balloon's index |
| `start_km` | distances to all 4 launch positions |
| `windows_hours` | the site's 4 windows, [open, close) in hours after launch (add to `start_time` for UTC) |
| `hits` | 0/1 per window: some balloon within 50 km at a 3 min sample inside the window |
| `closest_km` | per window, the closest any balloon came during it |
| `first_hit_hour` | per window, hours after launch of the first hit, null if none |
| `site_hits` | sum of `hits` |

A launch's visit fraction is the mean of `hits` over its 8 rows. The scorer asserts this equals `mission_scores`'
score for each launch.

Training-side boundary logs: `curve.jsonl` has one row per iteration, with `retired_share`, `episodes_any_retired`,
`exit_hour_median`, `train_visit_fraction` (in-box), `patches` (the first 4 patch indices) and every 50 iterations
`validation_visit_fraction`/`validation_by_launch`. `boundary.json` has episodes and retired balloons per patch.
`trained.json` holds the totals (`retired_share`, `patches_used`, `patch_episodes_min_max`). `scores/trained.jsonl`
collects the trained.json files.

## Gates

1. CPU tests (`target_distance_check.sh`). Launches drawn on the patch keep pilot.draw's geometry. The boxed
   environment equals fleet3's bit for bit when no edge is reached. Retired balloons stay inside the box, are held
   and score nothing. Training on patches is paired across sources. Site rows add up to the score. fleet3's fleet
   tests pass in the snapshot.
2. GPU smoke (`target_distance_smoke.sh`): the drift boundary check, then a 20-iteration run per source on the real
   patches with the full 2021 validation. Then the per-site reference rows, gated launch by launch: drift, steer and
   archive-sN on 2022 must equal fleet3's `baselines.jsonl` / `archive.jsonl` (max abs diff ≤ 1e-9).

## Boundary behaviour before training (measured, smoke 188564, H100; `scores/boundary-drift.json`)

Drift (no altitude change) on all 324 patches, the first 8 training launches of each (2,592 episodes per source):

| | BLE | calibrated cBottle |
|---|---|---|
| balloons retired by 48 h | 71.7 % | 85.1 % |
| episodes with any retirement | 96.0 % | 99.6 % |
| episodes with all 4 retired | 37.4 % | 59.5 % |
| exit hour, 10 / 50 / 90 % | 7.8 / 19.1 / 38.5 h | 6.2 / 15.8 / 35.4 h |
| per-patch retired share, 10 / 50 / 90 % | 0.38 / 0.75 / 0.97 | 0.63 / 0.89 / 1.00 |
| in-box visit fraction (drift) | 0.051 | 0.047 |

So the 1,000 km box binds hard for a fleet that starts 250 km out. Most training experience after about hour 16–19
has some or all balloons retired, more so in cBottle. This is the main limit of the design and is reported, not
corrected. For scale, global drift's visit fraction is 0.051 in 2021 and 0.048 in 2022 (fleet_baselines.md).

## Jobs

- Snapshot `SHA256SUMS` hash at submission `40981099…` (88 files). Gate 1 tests: 188264, then 189345 after the
  launch pool was rebuilt in numpy (18/18 pass both times, 3–4 min, 4 CPUs).
- Smoke 188564 (H100) was cancelled: building the pool from 41,472 small JAX arrays had not finished in 7 min. Its
  boundary check above is kept. Smoke 189346 (H100, 5 min) passed:
  - 20-iteration runs for both sources used all 324 patches. Both sources took the same patch order. About
    0.013 min per iteration alone on an H100.
  - The reference rows reproduce fleet3 exactly: 2022 drift / steer / archive-s1..5 per launch equal `baselines.jsonl`
    and `archive.jsonl` on 2,688 controller-launches (max abs diff 0).
  - 2021 reference means: drift 0.051, steer 0.102, archive 0.060 / 0.065 / 0.057 / 0.067 / 0.066, as in
    fleet_baselines.md.
  - The float32 in-JAX visit fraction equals the float64 score on every launch (gap 0).
- Training: 189937 (`ble`) and 189938 (`cbottle_calibrated`). Each runs five seeds at once on one H100 NVL
  (`TD_GRES=gpu:nvidia_h100_nvl:1`, because the Ada GPUs were full with duration1). `--requeue` is on. 189937 was
  preempted 14 s after starting and requeued; its r0 folders have no trained.json and are never scored.
- Scoring 189939 (CPU), `afterok` on both training jobs: learned rows for 2021 and 2022. Its outputs and
  `scores/SHA256SUMS` are written once.
- Commands: `cd ~/balloongym-transfer/targetdistance1 && TD_GRES=gpu:nvidia_h100_nvl:1 bash scripts/target_distance_queue.sh`
  (IDs in `queue.tsv`).

## Caveats known in advance

- Patch launches all start at hour 0 at the patch centre. The global launches start at `records.start_hours` and
  anywhere in 10S–10N. Patches came from 2019 ERA5 windows and their BLE/cBottle counterparts.
- The box is 500 km from the centre in each direction, and balloons start 250 km out. Many balloons will be retired
  before 48 h, more in calibrated cBottle (matched2: single-balloon box exits 0.48 per episode end vs BLE 0.17). So the
  arms train on different amounts of late-episode, all-balloons-flying experience. This is the finite-patch limit,
  logged and not corrected. A retired balloon's PPO samples stay in the batch with zero effect on the reward. That
  adds variance, not bias, and is the same in both arms.
- A site within 50 km of the box edge (one more than 450 km from the centre, near a side) cannot be hit from outside
  the box in training. Under the test it can.
- fleet3's environment and pilot clip longitude to the record's last grid column (359°) on global records, so a
  balloon crossing 0°/360° is held near 359°. This is unchanged here (shared by every controller and by fleet3).
  It is not measured.
