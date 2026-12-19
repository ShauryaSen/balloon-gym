# Targeted observation by distance (targetdistance1)

Offline analysis, tables and figure for the Dec 17 plan in `paper/EXPERIMENTS.md`. **No scores are in this folder.** `geometry.md` / `geometry.json` come from launch geometry alone. `results.*` and `by_distance.*` do not exist until real rows are analysed; tests build them from synthetic fixtures in a temp folder only.

## Run

From the repository root (plain NumPy and Matplotlib, no JAX; about 2 s for the tests, under a minute for a full 10,000-draw analysis):

```bash
cd paper/missions/by_distance
../../../.venv/bin/python -m pytest -q .                                  # 31 tests
../../../.venv/bin/python distance_build.py geometry --out .              # slot counts per band, no scores
../../../.venv/bin/python distance_build.py analyse --rows rows.jsonl --out .   # results.json/.md, by_distance.png/.pdf
```

## Geometry (measured from the launch draw, no scores read)

Fleet3 test launches: seeds 0 to 383 (month m = seeds 32(m-1)..32m-1), `PilotConfig` defaults, global record. `distance_geometry.draw` replays `balloongym.missions.draw`; `test_replay_equals_v2_draw_on_all_384_launches` runs v2's own `draw` source (cut out with `ast`, JAX stubbed, or imported where JAX exists) and finds the region centre, sites, windows and initial balloon positions equal on all 384 launches. Distance = great-circle km from a site's centre to the nearest initial balloon; bands half-open at the lower edge.

| band | sites | slots (x4 windows) |
|---|---|---|
| [0,50) | 112 | 448 |
| near [50,150) | 986 | 3,944 |
| middle [150,250) | 1,419 | 5,676 |
| far 250+ | 555 | 2,220 |

3,072 sites, 12,288 slots. Every month has at least 35 far sites (`geometry.md`). Distances run 2.7 to 361 km. Sites within 10 km of the 50 / 150 / 250 km edges: 86 / 342 / 257.

Assumption: the fleet3 test records have a global longitude axis (the 2 degree ERA5 records do), which fixes `lon0`'s draw. A regional record would change the geometry.

## Input mapping (until the raw-score worker's schema is known)

`distance_analysis.load_rows` reads JSONL, one flight per row:

| field | meaning |
|---|---|
| `arm` | `ble`, `cbottle_calibrated` (learned); `drift`, `steer` (references, optional) |
| `train_seed` | training seed, learned arms only; seed k of one arm pairs with seed k of the other |
| `launch_seed` | 0..383 |
| `hits` | 8 x 4 of 0/1, sites x open windows: `mission_scores.slot_hits(...)` of the flown track (the row the existing scorer already computes, `transfer_fleet_eval.py`, but stored per slot instead of summed) |
| `visits` | optional, checked equal to `sum(hits)` |

The existing fleet score rows (`transfer_fleet_eval._row`) keep only `visit_fraction`, `visits` and `sites_seen`, which cannot be split by distance. The raw scorer must therefore write the per-slot `hits` matrix (or per-flight lat/lon tracks, from which one line of code gives it). Missing launches, duplicates, misshaped hits and unpaired seeds are errors.

## Method

- Unit: a slot (site in one open window), counted once if any balloon is within 50 km while it is open. Rates are slots seen / slots in the band.
- Gap per seed pair k and band: calibrated minus BLE, percentage points. **Primary** = far gap minus near gap, mean over seed pairs. **Far gap** is reported alone; `far_gap_supported` is true only when its 95% interval is entirely above zero (my reading of the ledger's "positive far gap supported by uncertainty").
- 95% percentile bootstrap, 10,000 draws, seed 0: each draw resamples the 12 months and the seed pairs together; a flight keeps all 32 slots; rates are pooled over the resampled months. Reference arms (drift, steer): months only.
- Also reported: numerators and denominators, rates, the original overall score, first window vs later windows, each seed, edge moves of 10 km (one edge at a time), leave-one-month-out, and arm-seed-band cells with fewer than 10 slots seen (a label, not a rule).
- No tuning on test scores; none of these settings depends on any score.

## Files

`distance_geometry.py` (launch replay, bands, counts) · `distance_analysis.py` (loader, rates, bootstrap, sensitivity) · `distance_build.py` (CLI, markdown, figure) · `fixtures.py` (synthetic rows, tests only) · `reference_draw.py` (v2's `draw` for the equality test) · `test_by_distance.py` · `geometry.md`, `geometry.json`.
