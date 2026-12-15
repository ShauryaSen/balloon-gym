# Complete fidelity results appendix

Reproducible CSV tables and publication-ready booktabs LaTeX appendix covering all 73 planner (MPC) conditions and all 36 learner (QR-DQN) conditions from the November 2026 fidelity sweeps.

## Artifacts

- [`build.py`](build.py) — offline verification and build script (requires Python 3.9+ and NumPy; reads `paper/evidence/twr50.csv`, `paper/evidence/flights.csv`, `results/qrdqn/sweep/*/test.json`, and `results/qrdqn/r2-C*/test.json`).
- [`planner.csv`](planner.csv) — all 73 MPC/coast conditions across four 2021 dates (`2021-04-16`, `2021-07-16`, `2021-09-16`, `2021-10-16`), 32 paired launch seeds (`0..31`) per date (`9,344` unique flights), raw TWR50 (%), hours within 50 km, paired differences vs. `truth`, and paired `on - off` readings gains with 95% bootstrap intervals over the 32 launch seeds.
- [`learner.csv`](learner.csv) — all 36 QR-DQN conditions (`truth` from `r2-C1..5` plus 35 `sweep/` conditions) on `2021-07-16`, 5 training seeds (`1..5`) × 32 test launches (`5,760` test flights), per-seed TWR50 (%), 5-seed mean, sample SD, min–max range, hours, best-validation TWR50 (%) inside the training simulator, paired differences vs. 18-level `truth` (`r2-C1..5`) with 95% bootstrap intervals over 32 launches × 5 seeds, and July MPC (readings-on) reference comparison.
- [`appendix.tex`](appendix.tex) — compact booktabs LaTeX appendix designed for `\input{fidelity/appendix.tex}` from `paper/main.tex` using `rlj.sty` and `booktabs` with no extra packages.

## Reproduction

Run from the repository root:

```sh
python paper/fidelity/build.py
```

## Protocol notes

1. **Planner vs. learner manipulation:** In the planner sweep, the balloon always flies in true 18-level ERA5 winds and only the 12 h MPC prior/belief changes (`readings off` vs. `on/` with copy-specific 8-week error kernels). In the learner sweep, every policy flies at test time in true 18-level July wind with the real day-old forecast and onboard readings (`MEASURED_KERNEL`, $\sigma = 5.01\text{ m/s}$); only the training and validation simulator wind (`sim_truth`) changes while the real July forecast error (`truth - forecast`) subtracted from `sim_truth` stays fixed (`scripts/train_qrdqn.py`).
2. **Separate December reruns:** Do not mix these November 2026 scores with `paper/pilot/flights.csv` (Dec 11) or `paper/transfer/steps.csv` (Dec 13), which used BalloonGym commit `3fa87ae`, staggered start hours (`25..174`) in August–October, and strict `< 50 km` arrival counting.
3. **Missing / excluded items:** `2021-08-16` is omitted from `twr50.csv`/`flights.csv` (used in fitting the 8-week error covariance kernels); July-only MPC ablation arms (`climb=2`, `horizon=6/24h`, `base` error shapes, 3 h `greedy`, `reach`, `gap`) are excluded from `twr50.csv`; 33 of 36 QR-DQN conditions lack non-July evaluations; QR-DQN lacks `coast`, readings-off, and perfect-wind oracle runs; `sweep/persistence-s1..5` exists in `sweep/` though skipped by `scripts/score_fidelity_on.py`; and `r2-A1..5` (not selected on validation) is separate from setup C (`r2-C1..5`). The July error shapes are part of the registered test, reported below.

## Registered test

**Outcome: the level-difference hypothesis failed.** The design (`docs/fidelity-design-2026-11-06.md`, locked in f91fa39 on 5 November) said a balloon steers on differences between levels, so control loss should follow the error in those differences rather than the error in the wind. It followed the wind error. These numbers match the result first published in 9f77008 (17 November).

Over all 21 base-arm conditions (14 coarsened copies, five error shapes at 1x, two offsets at 2x), flown by MPC without readings on 16 July 2021:

| Rank correlation of control lost with | Value | 95% interval over launches |
|---|---:|---|
| Wind error | +0.90 | +0.86 to +0.95 |
| Level-difference error | +0.39 | +0.27 to +0.47 |
| Level-difference minus wind | −0.51 | −0.64 to −0.42 |

Resampling conditions instead, as the 17 November script did, gives a gap of −0.49 [−1.01, −0.04] (that figure is the bootstrap mean). The design did not say what the correlation's interval should resample. It paired losses over 32 launches.

**The five shapes at one size** (1x a day-old forecast, 5.01 m/s). Control lost is the share of MPC's time within 50 km that the copy costs relative to never steering (0 is nothing, 1 is all).

| Error shape | Control lost [95% over launches] | Wind error (m/s) | Level-difference error (m/s) |
|---|---|---:|---:|
| Uniform offset | 0.90 [0.79, 1.00] | 5.01 | 0.00 |
| Offset by altitude | 0.70 [0.58, 0.79] | 5.01 | 0.97 |
| Random | 0.67 [0.52, 0.81] | 5.02 | 0.00 |
| Random by altitude | 0.79 [0.68, 0.88] | 5.02 | 1.69 |
| Persistence | 0.80 [0.71, 0.88] | 5.01 | 2.34 |

- Wind error is matched by design, so these five alone cannot give a wind-error correlation. Their correlation with level-difference error is +0.21 [−0.41, +0.56] with tied ranks averaged (0.00 as the 17 November script ranks them).
- The uniform offset leaves level differences untouched and lost the most. It lost 0.20 [0.04, 0.37] more than the offset by altitude (0.12 [0.01, 0.24] at 2x).
- The random pair goes the other way: the level-changing field lost 0.11 [0.00, 0.24] more.

![Control lost against wind error and level-difference error](registered_test.png)

*Panel a spreads the five shapes sideways; all sit at 5.01–5.02 m/s. Hollow markers are the offsets at 2x. Vectors: [registered_test.pdf](registered_test.pdf).*

**How much rests on which conditions.** The 14 coarsened copies alone cannot separate the measures (+0.94 level difference, +0.96 wind), so the result comes from the error shapes. Without the two 2x offsets the gap is −0.31, and with only the 5 November conditions it is −0.35. Both exclude zero over launches but not over conditions ([`registered_correlations.csv`](registered_correlations.csv)).

**Departures from the 5 November text.**

- Fixed before the results: loss is measured against never steering (not against hindsight), in time within 50 km; launches are 10°S–10°N (not 20°N–50°N); truth is hourly; persistence, the 10-level rung, the climb arm and the 2x offsets were added; the amplitude ladder was dropped. An 8-launch dry run comparing persistence with truth preceded the sweep.
- Not run, on the evidence in this repository: the 16 January 2021 repeat, PPO, the reach and escape tasks for these copies, and the column rung.

**Limits of reproduction.** The two error measures are read from the stored flight rows. Recomputing them from weather needs `records/era5_tropics_jul2021_l18_1h.npz`, which is not in the repository. No interval over dates is possible because the shapes were flown only on 16 July.

```sh
.venv/bin/python paper/fidelity/registered_test.py
```

The script writes the figure, [`registered_test.csv`](registered_test.csv) (all 21 conditions), `registered_correlations.csv` and [`conditions.csv`](conditions.csv).

## When each of the 109 conditions was added

"Registered" means named in the 5 November text (f91fa39). The 17 November amendments to that file count as added before results. "Results" means 9f77008 (17 November, 19:58). Dates are commit times. [`conditions.csv`](conditions.csv) has one row per condition.

| Controller | Conditions | n | Added | Shown by |
|---|---|---:|---|---|
| Planner | `truth`; `levels:9,6,3,2,1`; `frames:6,12,24,frozen`; `grid:2,4,8` | 13 | registered | f91fa39, design ladders |
| Planner | `coast` | 1 | before results | ffca2dd, change 1 |
| Planner | `levels:10` | 1 | before results | ea6891a, change 7 |
| Planner | `frames:3` (3 h was the truth on 5 November) | 1 | before results | d0b5748, `DESIGN.md` 54 |
| Planner | `forecast_blind`, `forecast_assumed`, `forecast_measured` | 3 | after results | cedd048, `balloon_sim/fidelity.py` |
| Planner | `simplex`, `gp_ble`, `gp_fitted`, `persistence_scaled`, each `@0.5,1,2,3.5,5` | 20 | after results | 55915dc, `balloon_sim/fidelity.py` |
| Planner | `on/` versions of the 14 coarsened and 20 error-model copies | 34 | after results | 268471e, `DESIGN.md` 58 |
| Learner | all 36 (`truth`, `persistence`, 14 coarsened, 20 error models) | 36 | after results | b50295b (QR-DQN), 268471e (sweep) |

That is **13 registered, 3 added before results and 93 added after**. Some wind copies the learner and `on/` rows reuse are older than the rows: by copy alone the counts are 38, 8 and 63 (`wind_copy_status`). The 5 November text crossed readings only with the error shapes, so the `on/` coarsened copies were not registered. The planner appendix also averages April, September and October flights, all flown after the results. The registered shape conditions are not among the 109.

## Conditions no sentence in `paper/main.tex` uses

Read by hand on 14 December. Nothing was deleted. "Used" includes a plotted point in a figure the text or caption refers to; the appendix tables and the blanket pointer to them do not count.

- **Used (15):** planner `truth`, `coast`, `forecast_blind`, `forecast_measured`, `levels:10,9,6,3,2`; learner `truth`, `levels:10,9,6,3,2`. Of these, `coast`, the planner levels and learner `levels:10,9,3` appear only through figures.
- **Unused planner (64):** `forecast_assumed`; `levels:1`; all `frames:` and `grid:`; all 20 error models; all 34 `on/` conditions.
- **Unused learner (30):** `persistence`; `levels:1`; all `frames:` and `grid:`; all 20 error models.
