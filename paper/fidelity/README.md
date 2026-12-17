# Fidelity: what coarser wind data costs

How much station-keeping time is lost when the planner's wind data is made coarser, in height levels, time spacing and horizontal grid:

- [`knobs.pdf`](knobs.pdf) / [`knobs.png`](knobs.png): the figure
- [`knobs.md`](knobs.md): caption, limitation, where performance starts to fall, and the table
- [`knobs.py`](knobs.py): rebuilds all three from the stored flights (`.venv/bin/python paper/fidelity/knobs.py`)

It covers four 48 h periods (starting 16 April, July, September and October 2021), 32 launches each, and one controller (MPC without onboard readings), pooled and per period. No flight is rerun.

## Complete results appendix

Reproducible CSV tables and publication-ready booktabs LaTeX appendix covering all 73 planner (MPC) conditions and all 36 learner (QR-DQN) conditions from the November 2026 fidelity sweeps.

### Artifacts

- [`build.py`](build.py) — offline verification and build script (requires Python 3.9+ and NumPy; reads `paper/evidence/twr50.csv`, `paper/evidence/flights.csv`, `results/qrdqn/sweep/*/test.json`, and `results/qrdqn/r2-C*/test.json`).
- [`planner.csv`](planner.csv) — all 73 MPC/coast conditions across four 2021 dates (`2021-04-16`, `2021-07-16`, `2021-09-16`, `2021-10-16`), 32 paired launch seeds (`0..31`) per date (`9,344` unique flights), raw TWR50 (%), hours within 50 km, paired differences vs. `truth`, and paired `on - off` readings gains with 95% bootstrap intervals over the 32 launch seeds.
- [`learner.csv`](learner.csv) — all 36 QR-DQN conditions (`truth` from `r2-C1..5` plus 35 `sweep/` conditions) on `2021-07-16`, 5 training seeds (`1..5`) × 32 test launches (`5,760` test flights), per-seed TWR50 (%), 5-seed mean, sample SD, min–max range, hours, best-validation TWR50 (%) inside the training simulator, paired differences vs. 18-level `truth` (`r2-C1..5`) with 95% bootstrap intervals over 32 launches × 5 seeds, and July MPC (readings-on) reference comparison.
- [`appendix.tex`](appendix.tex) — compact booktabs LaTeX appendix designed for `\input{fidelity/appendix.tex}` from `paper/main.tex` using `rlj.sty` and `booktabs` with no extra packages.

### Reproduction

Run from the repository root:

```sh
python paper/fidelity/build.py
```

The earlier exploratory analysis at the bottom has its own command and needs an input record that is not in the repository (see Reproducing).

### Protocol notes

1. **Planner vs. learner manipulation:** In the planner sweep, the balloon always flies in true 18-level ERA5 winds and only the 12 h MPC prior/belief changes (`readings off` vs. `on/` with copy-specific 8-week error kernels). In the learner sweep, every policy flies at test time in true 18-level July wind with the real day-old forecast and onboard readings (`MEASURED_KERNEL`, $\sigma = 5.01\text{ m/s}$); only the training and validation simulator wind (`sim_truth`) changes while the real July forecast error (`truth - forecast`) subtracted from `sim_truth` stays fixed (`scripts/train_qrdqn.py`).
2. **Separate December reruns:** Do not mix these November 2026 scores with `paper/pilot/flights.csv` (Dec 11) or `paper/transfer/steps.csv` (Dec 13), which used BalloonGym commit `3fa87ae`, staggered start hours (`25..174`) in August–October, and strict `< 50 km` arrival counting.
3. **Missing / excluded items:** `2021-08-16` is omitted from `twr50.csv`/`flights.csv` (used in fitting the 8-week error covariance kernels); July-only MPC ablation arms (`climb=2`, `horizon=6/24h`, `base` error shapes, 3 h `greedy`, `reach`, `gap`) are excluded from `twr50.csv`; 33 of 36 QR-DQN conditions lack non-July evaluations; QR-DQN lacks `coast`, readings-off, and perfect-wind oracle runs; `sweep/persistence-s1..5` exists in `sweep/` though skipped by `scripts/score_fidelity_on.py`; and `r2-A1..5` (not selected on validation) is separate from setup C (`r2-C1..5`). The July error shapes are analysed in the earlier exploratory section at the bottom.

## When each of the 109 conditions was added

"Named 5 Nov" means named in the 5 November design note (f91fa39). The 17 November amendments to that file count as added before results. "Results" means 9f77008 (17 November, 19:58). Dates are commit times. [`conditions.csv`](conditions.csv) has one row per condition (its `status` column says `named 5 Nov`, where earlier versions said `registered`).

| Controller | Conditions | n | Added | Shown by |
|---|---|---:|---|---|
| Planner | `truth`; `levels:9,6,3,2,1`; `frames:6,12,24,frozen`; `grid:2,4,8` | 13 | named 5 Nov | f91fa39, design ladders |
| Planner | `coast` | 1 | before results | ffca2dd, change 1 |
| Planner | `levels:10` | 1 | before results | ea6891a, change 7 |
| Planner | `frames:3` (3 h was the truth on 5 November) | 1 | before results | d0b5748, `DESIGN.md` 54 |
| Planner | `forecast_blind`, `forecast_assumed`, `forecast_measured` | 3 | after results | cedd048, `balloon_sim/fidelity.py` |
| Planner | `simplex`, `gp_ble`, `gp_fitted`, `persistence_scaled`, each `@0.5,1,2,3.5,5` | 20 | after results | 55915dc, `balloon_sim/fidelity.py` |
| Planner | `on/` versions of the 14 coarsened and 20 error-model copies | 34 | after results | 268471e, `DESIGN.md` 58 |
| Learner | all 36 (`truth`, `persistence`, 14 coarsened, 20 error models) | 36 | after results | b50295b (QR-DQN), 268471e (sweep) |

That is **13 named 5 Nov, 3 added before results and 93 added after** (checked against `conditions.csv`). Some wind copies the learner and `on/` rows reuse are older than the rows: by copy alone the counts are 38, 8 and 63 (`wind_copy_status`). The 5 November text crossed readings only with the error shapes, so the `on/` coarsened copies were not named then. The planner appendix also averages April, September and October flights, all flown after the results. The seven shape conditions of the base arm are not among the 109.

## Conditions no sentence in `paper/main.tex` uses

Read by hand on 14 December. Nothing was deleted. "Used" includes a plotted point in a figure the text or caption refers to; the appendix tables and the blanket pointer to them do not count.

- **Used (15):** planner `truth`, `coast`, `forecast_blind`, `forecast_measured`, `levels:10,9,6,3,2`; learner `truth`, `levels:10,9,6,3,2`. Of these, `coast`, the planner levels and learner `levels:10,9,3` appear only through figures.
- **Unused planner (64):** `forecast_assumed`; `levels:1`; all `frames:` and `grid:`; all 20 error models; all 34 `on/` conditions.
- **Unused learner (30):** `persistence`; `levels:1`; all `frames:` and `grid:`; all 20 error models.

## Earlier exploratory analysis, not used in the paper

### Exploratory analysis: which error measure tracks control loss?

**Question.** Across forecast-degradation conditions for July station keeping, which measure of the forecast's error goes with the loss in control performance: the plain wind error, or the error in the differences between adjacent levels (the thing a balloon steers on)? This is an exploratory analysis of what predicts control loss. It is not presented as a test of a prior claim. The 5 November design note (`docs/fidelity-design-2026-11-06.md`, f91fa39) listed some of these conditions before any results, so the history of each condition is shown below for the reader to weigh.

**Setup (measured).** MPC without readings flies each degraded copy of the wind in the true 16 July 2021 weather, launches 10°S–10°N, 32 paired launches per condition. *Control lost* is the share of MPC's time within 50 km that the copy costs relative to never steering: (truth − copy) / (truth − coast), ratio of means over launches (0 is nothing, 1 is all). The two error measures are the RMS error per component of the copy's wind against the truth, and the same for the differences between adjacent levels, both over the launch band and averaged over launches. A rank correlation is Spearman's, ties averaged (errors rounded to 0.001 m/s so float noise near zero counts as a tie). Its interval is the 2.5–97.5 percentile over 10,000 resamples of the 32 launches, paired across conditions.

#### Which conditions, and when each was chosen

Dates are commit times; "results" means 9f77008 (17 November, 19:58), the first published scores.

| Set | Conditions | n | Chosen |
|---|---|---:|---|
| Coarsened copies named 5 Nov | `levels:9,6,3,2,1`; `frames:6,12,24,frozen`; `grid:2,4,8` | 12 | before results |
| Error shapes named 5 Nov, at 1x a day-old forecast (5.01 m/s) | uniform offset, offset by altitude, random, random by altitude | 4 | before results |
| Added before results (17 Nov amendments) | `levels:10`, `frames:3`, persistence, uniform offset and offset by altitude at 2x | 5 | before results |
| Error models, in m/s | `simplex`, `gp_ble`, `gp_fitted`, `persistence_scaled`, each at 0.5, 1, 2, 3.5, 5 | 20 | **after results** (55915dc, 18 Nov) |

**Chosen before results: 21. Chosen after results: 20. All: 41.** These are the conditions of one July 16 sweep flown the same way and scored the same way. The three groups differ in how far the reader should trust a pattern: the 21 were fixed without sight of any result, while the 20 error models were added the day after, with sizes on a grid the code calls "a choice (assumed)", so nothing in the earlier design constrained them. All 41 share one truth and one coast baseline (checked).

Of the 109 appendix conditions (the planner and learner tables above), 16 were chosen before results and 93 after (`conditions.csv`: 13 named 5 Nov, 3 added before results, 93 added after results; counts checked). Only 34 of them can enter this analysis: the 14 coarsened copies (12 named 5 Nov, `levels:10` and `frames:3` added before results) and the 20 error models. The seven shape conditions are in the 21 but not among the 109. Left out because their control loss is not defined the same way: `truth`, `coast` and `forecast_*` (no copy error), the 34 `on/` conditions (readings correct the copy in flight) and the 36 learner conditions (trained inside the copy, no coast baseline).

#### Result

Rank correlation of control lost with each error measure, 95% interval over launches in brackets ([`registered_correlations.csv`](registered_correlations.csv)):

| Conditions | n | Wind error | Level-difference error | Level minus wind |
|---|---:|---|---|---|
| Chosen before results | 21 | +0.92 [+0.87, +0.96] | +0.40 [+0.27, +0.47] | −0.52 [−0.65, −0.42] |
| Chosen after results (error models only) | 20 | +0.97 [+0.92, +0.98] | +0.79 [+0.68, +0.87] | −0.19 [−0.26, −0.08] |
| All conditions | 41 | +0.94 [+0.90, +0.96] | +0.51 [+0.44, +0.56] | −0.43 [−0.50, −0.36] |

With the ranking used in the 17 November script (ties broken by order, so by float noise at zero) the 21 give +0.90 [+0.86, +0.95] with wind error and +0.39 [+0.26, +0.47] with level-difference error; both are in the CSV.

![Control lost against wind error and level-difference error](registered_test.png)

*One point per condition. Solid: chosen before results (21). Open: chosen after results (20). Rank correlation (ties averaged) with its 95% interval over launches, for the 21 and for all 41. Vectors: [registered_test.pdf](registered_test.pdf).*

What the numbers say, and what they do not:

- **Wind error is the better single predictor in every set**, and its correlation changes little with the set (+0.92 to +0.97). The level-difference correlation depends strongly on which conditions are included (+0.40, +0.79, +0.51).
- **The error models cannot separate the measures well.** Each model's two errors scale together with its size, so within a model the two rankings agree; the high level-difference correlation among the 20 (+0.79) is probably this, though no run isolates it (assumed). The 14 coarsened copies alone also cannot separate them (+0.94 level difference, +0.96 wind). What separates them is the error shapes at one wind error.
- **The five shapes at 1x** (wind error 5.01–5.02 m/s by construction) are the cleanest contrast. Their loss is below, and their correlation with level-difference error is +0.21 [−0.41, +0.56], which is uninformative with five points.

| Error shape | Control lost [95% over launches] | Wind error (m/s) | Level-difference error (m/s) |
|---|---|---:|---:|
| Uniform offset | 0.90 [0.79, 1.00] | 5.01 | 0.00 |
| Offset by altitude | 0.70 [0.58, 0.79] | 5.01 | 0.97 |
| Random | 0.67 [0.52, 0.81] | 5.02 | 0.00 |
| Random by altitude | 0.79 [0.68, 0.88] | 5.02 | 1.69 |
| Persistence | 0.80 [0.71, 0.88] | 5.01 | 2.34 |

  The uniform offset leaves level differences untouched and lost the most: 0.20 [0.04, 0.37] more than the offset by altitude (0.12 [0.01, 0.24] at 2x). The random pair goes the other way: the level-changing field lost 0.11 [0.00, 0.24] more. So a copy with no error in the level differences can still lose most of the control.
- **How much rests on which conditions (before-results set).** Without the two 2x offsets the level-difference correlation is +0.59 [+0.43, +0.64] against +0.91 for wind; with only the 16 conditions named 5 November it is +0.54 [+0.35, +0.59] against +0.90. The gap stays negative in each.
- **What the intervals cover.** They resample the 32 launches within one date. They do not cover the choice of conditions, which is the larger uncertainty. Resampling conditions instead gives a level-minus-wind gap for the 21 of −0.50 [−1.02, −0.05] (bootstrap mean), and for all 41 of −0.43 [−0.77, −0.14]. No interval over dates is possible: the shapes and error models were flown only on 16 July.
- **Not run:** the 16 January 2021 repeat, PPO, reach and escape tasks for these copies, and the column rung named on 5 November.

#### Reproducing

The analysis recomputes both error measures from the weather, so it needs the input record. The record is not in the repository.

| | |
|---|---|
| File | `era5_tropics_jul2021_l18_1h.npz`, 358,123,875 bytes |
| SHA-256 | `3fdd5acd7032ee0aeadc9dadf1592ea45dcc969bb7b909ce921d8be294f20a32` |
| Cluster | `unicorn:/home/sps252/balloon-records/era5_tropics_jul2021_l18_1h.npz` (19:35 on 17 November) |
| Built by | `balloon-records/build_tropics.sh` on the cluster: `unicorn/make_zermelo_record.py --start 2021-07-16T00 --hours 240 --step 1 --box -30 30 0 358 --deg 2.0 --levels 0..17 --forecast-lag 24` (balloon-env-dev; the record dates from 17 November, that repository's head today is e058a3f) |
| Local copy | `records/era5_tropics_jul2021_l18_1h.npz` (git-ignored, not committed) |

```sh
scp unicorn:balloon-records/era5_tropics_jul2021_l18_1h.npz records/
.venv/bin/python paper/fidelity/registered_test.py --record records/era5_tropics_jul2021_l18_1h.npz
```

The script (about 7 minutes on a laptop CPU, no GPU) checks the SHA-256 and recomputes both error measures for each of the 41 conditions and 32 launches (1,312 copies) with the repository's `balloon_sim` (JAX 0.11.2), then compares them with the values in the flight rows. The largest difference is 1.9e-6 m/s ([`recompute_check.csv`](recompute_check.csv)); the script stops if one exceeds 1e-4 m/s. The scores are read from the stored flight rows (`results/rows-fidelity-2026-11-17.jsonl`, `results/rows-errors-2026-11-18.jsonl`); no flight is rerun. The 21 conditions are also checked against the table in `docs/fidelity-results-2026-11-17.md`. `--out DIR` writes the outputs elsewhere.

It writes [`registered_test.csv`](registered_test.csv) (41 conditions, with the column `chosen`), `registered_correlations.csv`, `recompute_check.csv`, [`conditions.csv`](conditions.csv) and the figure. The file names keep "registered" from the 17 November write-up. Regenerated from the committed rows, the original 21 rows of `registered_test.csv` and the first ten rows of `registered_correlations.csv` are identical to the committed versions (difference 0 at four decimals). The set names in the correlations file were reworded; the new rows (error models, all 41) are appended.
