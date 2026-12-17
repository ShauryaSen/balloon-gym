# Writing pack (2026-12-17, 04:30 ET)

One row per thing the paper can say. Every number is **measured** by our runs unless marked *cited* or *assumed*; the file named holds the table, the figure script and the caveats. Scores are hours within 50 km out of a 48 h flight, mean ± s.d. over 5 training runs, unless stated.

`main.tex` still has the old outline (wind detail, then the generator). The evidence now supports a different order, below.

## The claim

BalloonGym is an open, fast benchmark for balloon control that scores any controller on fixed launches in real historical weather, across three tasks. It trains a controller hundreds of times faster than BLE with the same balloon model, its rankings hold across four test years and two learning algorithms, and today's controllers still sit far below a planner that knows the true wind.

## 1. Beside BLE (Table 1)

| Statement | Number | File | Caveat to print |
|---|---|---|---|
| Training speed, same balloon model as BLE | 7,901 vs 23.2 transitions/s: **341×** | `benchmark/physics.md` | Throughput measured with a stand-in environment in the benchmark script. Full training runs with BLE's balloon cost 1.9–2.1 GPU-hours per controller (`benchmark/into_ble.md`), against about 1 with the simple balloon |
| Training speed, our default simple balloon | 11,100 vs 23.2: **480×**; 40M transitions in 60 min | `benchmark/speed.md` | Not like for like: BLE models power, pump, sun |
| Simulator alone, one CPU core | BLE 68 steps/s; ours 13,346 with BLE's balloon (196×), 370,000 simple | `benchmark/physics.md`, `speed.md` | Same node (Xeon Gold 6448Y) |
| Simulator on one GPU | 2.4M steps/s with BLE's balloon, 57.8M simple, at 16,384 balloons | same | BLE cannot batch |
| Where BLE's time goes | 59 % observation (29 % wind estimate, 20 % sun), 22 % balloon, 15 % wind lookup | `benchmark/speed.md` | One profiled episode |
| Scoring cost | BLE: 25–33 min for 100 flights on one core. Ours: 2,304 flights in 2 min on 3 cores | `benchmark/speed.md` | |
| Install | BLE's pinned file fails three ways today; works with old pip/setuptools, 8 min 41 s, trainer needs one pin relaxed. Ours: 3 commands | `benchmark/speed.md` | One sentence in the paper is enough |
| Tasks | 3 (station keeping, fleet area coverage, targeted observation) vs 1; multi-balloon API vs none | `v2/README.md` | |
| Our copy of BLE's balloon matches BLE | 12 m RMS altitude (0.9 % of range), same safety action on 99.94 % of steps | `benchmark/physics.md` | Sun formula differs by up to 2.7°; failure handling never exercised. Two bugs in the original copy were fixed first (pump table order, sunrise rule) |
| BLE forecast error vs real | BLE about 1.0 m/s; ours assumes 3.2; real day-old error 5.73 (section 4) | `related/README.md` §0.2, `flights/README.md` | BLE figure is our re-implementation of its noise |

## 2. BLE's own test against real weather (Fig. 2)

Google's shipped controllers, flown inside unmodified BLE. Percent of time within 50 km, 95 % interval over flights. File: `benchmark/ble_real.md`.

| Controller | BLE generated (384 seeds) | ERA5 2021 | ERA5 2022 | 2022, day-old forecast | 2022, start on station |
|---|---|---|---|---|---|
| perciatelli44 | 34.9 [31.7, 38.2] | 28.9 | 26.7 [23.8, 29.7] | 19.3 [16.9, 21.8] | 33.0 |
| station_seeker | 31.7 [28.5, 34.9] | 23.9 | 23.3 [20.5, 26.1] | 17.8 | 29.5 |
| random | 4.9 | 2.1 | 3.2 | | |

- Say: BLE's generated test overstates its controllers' score on real weather by about a quarter, and a realistic forecast halves it.
- Caveat to print: these percentages must not share a column with BalloonGym's scores (BLE's balloon has power and pump limits and starts 0–200 km off station). Published perciatelli44 is 31.78 ± 0.60 % on 10,000 seeds (*cited*, arXiv 2511.07761).
**BalloonGym-trained controllers flown inside unmodified BLE** (same 384 generated seeds; mean ± s.d. over 5 runs [interval over flights]). File: `benchmark/into_ble.md`.

| Trained in BalloonGym on | Score inside BLE |
|---|---|
| Real ERA5, BLE's balloon | 28.4 ± 1.3 [25.9, 31.1] |
| Real ERA5, simple balloon | 28.1 ± 1.0 [25.3, 30.8] |
| BLE-like weather, BLE's balloon, BLE's start and forecast noise | 25.4 ± 0.9 [23.2, 27.7] |

- By the rule written before scoring: **not competitive** (the line was station_seeker's lower bound, 28.5; the best row misses by 0.1). Say: a controller trained here in about 2 GPU-hours reaches 81 % of Google's shipped controller and 90 % of BLE's rule on BLE's own test; it does not match them.
- Training with BLE's balloon recovers the 2.6 h lost on 2021: 15.50 ± 0.31 against 12.39 ± 0.24 for simple-balloon controllers flown on BLE's balloon.
- Caveats: an adapter rebuilds our observation from what a BLE agent sees (validated to 6.6e-5; a first version failed a re-check on float precision and was replaced, disclosed). Why BLE-like training scored lower is untested. Do NOT write "perciatelli44 took 40 days to train" without re-opening the source: it was quoted by a search worker from Reincarnating RL (arXiv 2206.01626) and is not in `related/README.md`.

## 3. Leaderboard: station keeping on real weather (Table 3)

Files: `sources/v2_test.md` (2022), `sources/years.md` (2020, 2023, 2024), `sources/ppo.md` on branch `ppo-second-learner`.

| Controller / trained on | 2020 | 2022 | 2023 | 2024 |
|---|---|---|---|---|
| Drift | 2.75 | 2.72 | 2.91 | 2.43 |
| Planner, day-old forecast + readings | 10.13 | 11.08 | 10.53 | 9.53 |
| QR-DQN, real ERA5 3 windows | 11.27 | 12.14 ± 0.23 | 11.78 | 10.58 |
| QR-DQN, real ERA5 6 years | 11.48 | 12.50 ± 0.35 | 12.06 | 10.92 |
| PPO, real ERA5 3 windows | | 12.24 ± 0.22 | | |
| QR-DQN, our fixed cBottle | 10.75 | 11.65 ± 0.31 | 11.00 | 10.20 |
| QR-DQN, fitted random wind | 10.36 | 11.30 ± 0.46 | 11.02 | 9.90 |
| QR-DQN, original cBottle | 7.58 | 7.45 ± 0.60 | 7.87 | 7.20 |
| Planner given the true wind | 16.87 | 18.93 | 18.05 | 15.98 |

- **Rankings hold across years**: Spearman with 2022 is 0.90, 0.95, 1.00; none of 43 separated pairs flips. 2023 is the opposite QBO phase (*cited*, NOAA CPC index). Nothing was selected on the new years.
- **Rankings hold across learners**: 8 of 8 pairs separated under QR-DQN keep their order under PPO. PPO needed 30-minute action holds (tuned on 2021 only, 12 settings).
- **Headroom**: the best learned controller closes 60–63 % of the gap from drift to the true-wind planner every year; about 6 h remain.
- **Time to a score**: the 3-window ERA5 controller passes the planner (12.47 h on 2021) after 1.28M transitions, about 3 GPU-minutes (`benchmark/time_to_score.md`). Appendix: the curve starts near planner level and only 4 of 5 runs stay above 95 % of final.
- Caveats: planner keeps more readings than the policies and its correction window is 84 h instead of 14 h (package defaults, untouched). Checkpoints are the best of 63 on 128 validation launches of 2021. Monthly means range from about 3.5 h (Aug) to 18 h (Mar).
- Missing: PPO on the other years; more algorithms; the same table for the fleet tasks.

## 4. How close is historical weather to real flight (Fig. 4)

780 real Loon flights, 663,000 flight-hours, 2014–2019. File: `flights/README.md`. Data: Zenodo 10.5281/zenodo.5119968, CC BY 4.0 (*cited*).

| Statement | Number |
|---|---|
| ERA5 wind error where balloons flew, RMS per component | 3.55 m/s [3.50, 3.61] |
| Day-old ERA5 error (our forecast convention) | 5.73 m/s [5.60, 5.85]; 4.34 within ERA5 itself |
| Simulated vs real balloon, same altitude trace | 177 km median at 24 h (65–377); 317 km at 48 h; about half the distance travelled |
| Full-resolution ERA5 vs our 1°, 6-hourly copy | 3.52 vs 3.51 m/s from Loon (4 windows) |
| ERA5 vs radiosondes, 2022 | 4.15 m/s; 27 % of north–south reversals kept (`sondes/2022/README.md`) |

- Say: wind statistics are realistic (matches Cadiou et al. 2026, 3.76/3.24, *cited*); single trajectories are not reproduced; our assumed 3.2 m/s forecast error is optimistic and BLE's 1.0 more so.
- Caveats to print: independence from ERA5 is *assumed* (no source found saying ERA5 assimilated Loon winds; ERA5's observation documentation not checked). Loon "wind" is GPS drift. Segment-continuation rule was loosened after a 4-window trial (ledger).
**Score against forecast error, 2021** (`fidelity/forecast_error.md`):

| Forecast error, m/s | 0 | 1 | 3.2 | 5 | 5.7 |
|---|---|---|---|---|---|
| Planner + readings | 20.6 | 19.9 | 15.6 | 13.4 | 11.7 |
| Planner, no readings | 20.6 | 18.9 | 10.4 | 7.6 | 6.9 |
| Learned (trained on day-old forecast) | 15.4 ± 0.1 | 15.3 | 14.9 | 14.1 | 14.0 ± 0.4 |
| Learned, trained at that error (2–3 runs) | 17.5 ± 0.4 | 17.4 | 16.4 | 16.3 | – |

- Say: which controller looks best depends on the forecast error the benchmark assumes. At BLE's 1.0 m/s the planner leads the learned controller by 4.6 h; at the real 5.7 it trails by 2.3 h. Our day-old forecast is 5.24 m/s off along these launches.
- Caveats: bottom row has 2–3 runs per point; controllers trained on synthetic error score only 13.5–14.0 on the real day-old forecast; flights shift by a few steps between machine types, so learned rows come from one job on one machine.

## 5. What the score responds to (Table 5)

| Setting | Cost, hours lost | File |
|---|---|---|
| Training weather source, once vertical structure is right | under 1 h between real ERA5, BLE's generator, fitted random wind, our cBottle | `sources/v2_test.md`, `sources/matched.md` |
| Training weather with two wind heights (original cBottle) | 4–5 h, every year, both learners | same |
| Amount of real weather, 3 windows vs 312 | 12.14 vs 12.36; not consistent across years | `sources/years.md` |
| Balloon model: train simple, fly BLE's | 2.6 h (14.97 → 12.39 on 2021) | `benchmark/physics.md` |
| Vertical levels 18 → 10 / 6 / 3 (planner) | 1.7 / 5.7 / 13.0 | `fidelity/knobs.md` |
| Time step 1 h → 3 h / 24 h | 0.8 / 7.9 | same |
| Grid 2× / 8× coarser | 2.2 / 10.6 | same |

**cBottle, one paragraph.** Small-area setup with identical forecast error (`sources/matched.md`, `years.md`): BLE's generator 11.46 ± 0.28, real ERA5 11.29 ± 0.39, fitted random wind 11.19 ± 0.20, our fixed cBottle 10.96 ± 0.17, original 7.43 ± 0.36 on 2022. BLE's generator beats our cBottle in all four test years (0.29–0.65 h). Our fix recovers about 3.5 h over the released model. Against fitted random wind it is "comparable" (ahead under QR-DQN, behind under PPO). Caveat: training episodes are cut off at the patch edge at different rates by source (BLE 0.17, ours 0.48 per episode end).

## 6. Fleet tasks (thin)

`missions/fleet_baselines.md`. 2022, fraction of the disk covered / of sites observed.

| Task | Drift | Rule | Learned |
|---|---|---|---|
| Area coverage | 0.069 | 0.115 | 0.093 ± 0.005 |
| Targeted observation | 0.048 | 0.109 | 0.057 ± 0.002 |

- Say: open problem, the learned controller does not beat a simple rule.
- Caveats: task settings (4 balloons, 500 km disk, 100 km footprint, 8 sites open 6 h in 12) are *assumed*, not confirmed with the advisor's team. No ceiling row yet. `missions/fleet_sources.md` is confounded and validation-only; leave it out.

## Not yet true

- The test weather files cannot be downloaded by an outsider. The code path exists (`records.HUB`), the host name is empty.
- `main.tex` outline predates all of this.
- Fleet settings unconfirmed; one learner on the fleet tasks.

## Where things are

- Branch `fidelity-readings-rl` holds everything above, including PPO. `main` has the state as of the evening of Dec 16 plus the collaborator's branch.
- Ledger with plans, reading rules written before scoring, job ids: `paper/EXPERIMENTS.md`.
- Independent review of the paper's weak points: summarised in the thread; its ranked list is the source of sections 3–5 here.
