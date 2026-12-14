# Plan: experiments and evaluation for the transfer paper (2026-12-13)

Scope: the transfer experiment on station keeping (train on a wind source, select on ERA5 2021, test on ERA5
2022), its evaluation script, run matrix, compute, statistics and figures. Plan only; nothing built or launched.
Tags: **measured** (our runs/logs), **cited** (from the literature, link not re-checked today), **assumed**.

## 0. What exists and what is missing

- Exists (measured): balloongym trains QR-DQN on **one** record (`balloongym/train.py:train_qrdqn`,
  `balloongym/sim/qrdqn.py:make`) and scores any controller on one record (`balloongym/benchmark.py:evaluate`,
  `scripts/evaluate.py`), test seeds 0-31, CI helper `benchmark.summary` (bootstrap over launches only).
- Missing, and on the critical path:
  1. **Training on many records.** `qrdqn.make` closes over `truth`/`forecast` as jit constants. Fine for a 240 h
     record; a 13-year field (GBs) as a closure constant will blow up compile time and memory. It must become an
     argument of `start`/`run`, and the field must be a resident pool of shards resampled during training.
  2. **Evaluation across a year** (12 monthly 2022 records, 384 launches) with seed- and launch-level intervals.
  3. Persistence forecast without a second copy of the field (`wind.persistence` copies; a 24 h-shifted view of
     the same array costs nothing).
- Work on the `raw-twr50` branch (`/Users/shauryasen/Dev/balloongym-raw/v2`), since it already drops the
  normalized score. All new code is in balloongym; balloon-sim stays read-only.

## 1. Evaluation

**Region: tropics, launches within 10 deg of the equator** (what balloongym station keeping uses now:
`fidelity.LAUNCH_BAND = (-10, 10)`, measured in code; the same as Pasetsky et al. and BLE, cited). Station =
launch point, longitude uniform over the globe, start time uniform within the record (`records.start_hours`).
Mid-latitudes: out of the main paper (see decisions).

**Test set: ERA5 2022, 384 launches = 32 per calendar month.** Launch seeds `32*m + i` (m = 0..11, i = 0..31)
on record `era5_tropics_2022-MM_*`; every controller and policy flies the same 384. Why 384 (assumed from our
numbers): per-launch TWR50 sd is about 0.2 (measured, r2-C1 test.json), so a level's 95% half-width is about
1.96*0.2/sqrt(384) = 0.02; paired differences between two agents have smaller sd, so about +-0.01. The current
32 launches give +-0.07, too wide to separate sources.

**Validation: ERA5 2021, 128 launches** across 12 months, in training format (1 deg, 6-hourly), resident on the
GPU next to the training pool (about 3-4 GB fp32 for a +-25 deg band; assumed from grid arithmetic). Every
source selects its checkpoint here (locked design); `params_last` is also saved and reported as a sensitivity
check, since selecting on real 2021 leaks a little real data into every arm equally.

**Own-source score and the gap.** Each policy is also scored on 384 launches drawn from its own training source
(for ERA5-n-years: launch times and sites inside its training years; for generated sources: the same pool).
Gap = own-source TWR50 minus 2022 TWR50: what the simulator promises versus what real wind delivers. This is the
"why a generator" evidence alongside the scaling curve (1-year ERA5 should look good on itself and fall on
2022 if it memorizes; assumed, to be measured).

**Reference rows (no training), on the same 384 test launches:** coast, MPC (readings on), MPC readings-off
(`mpc_blind`), MPC on true wind (`mpc_truth`). These do not depend on a training source.

### Files

- `balloongym/evalset.py` (new): `TEST_MONTHS = [f"2022-{m:02d}" for m in 1..12]`, `test_seeds(month_index)`,
  `VALID_*` likewise for 2021; `iter_test(task)` yields (month, Wind, seeds).
- `scripts/eval_transfer.py` (new), one row per (controller or policy, launch):
  `{run_id, source, years, train_seed, split: test|own, month, launch_seed, twr50, ckpt: best|last}`
  ```
  python scripts/eval_transfer.py --controller mpc --split test --out rows/ref/mpc.jsonl
  python scripts/eval_transfer.py --controller qrdqn --params runs/T/era5-13y-s3/params_best.npz --split test --out rows/era5-13y-s3.jsonl
  python scripts/eval_transfer.py --controller qrdqn --params ... --split own --source era5 --years 13 --out ...
  ```
  It loops `evalset.iter_test` and calls the existing `benchmark.evaluate` per month (no new scoring code).
- `balloongym/stats.py` (new): `hier_bootstrap(rows, B=10_000)` (resample seeds, then launches within month,
  stratified by month), `paired_diff(a, b)` (same launches), rliable wrappers (`get_interval_estimates` over
  runs, `probability_of_improvement`, `create_performance_profile`), `table(rows) -> markdown`.
- `scripts/figures_transfer.py` (new): the figures in section 5 from `rows/*.jsonl` and training curves.

## 2. RL training pipeline

**Agent: QR-DQN, setup C (3 x 256, lr 5e-5), BLE's recipe otherwise. No PPO.**
- Measured: C selected on validation, test 0.315 +- 0.012 (5 seeds, Nov 18); 0.319 +- 0.016 on the sweep week
  and 0.21-0.30 on three unseen weeks in balloongym (Dec 11), at or above MPC.
- Measured cost: 40M transitions in 47-51 min on one RTX 6000 Ada (r2-C1 curve, sacct 788305); setup A
  (8 x 600) about 114 min. Evaluation of 32 launches about 25 s on 4 CPUs incl. JIT (sacct 841948_16).
- PPO in balloongym exists only for the fleet tasks (`train.py:train_ppo` refuses station keeping); no
  station-keeping PPO number exists. BLE's agent is QR-DQN (cited). Adding PPO costs a port plus tuning, with no
  measured baseline: cut.

**How training consumes many records (new `balloongym/pool.py`):**
- Input contract (from the wind-records and generator workstreams): per source, a directory of shard `.npz`
  files in the record contract (u, v (time, level, lat, lon), hours, altitude per level, 18 levels 49-66),
  global longitude, latitude cropped to at least +-25 deg, **each shard a contiguous span of at least 84 h**
  (24 h of history for the persistence forecast + 48 h episode + 12 h margin, `records.HISTORY_HOURS`,
  `MARGIN_HOURS`). Monthly shards are the natural unit.
- `Pool(shard_paths, resident_hours, rng)`: keeps R hours of shards on the GPU (default about 1 year-equivalent,
  4 GB fp32 at 1 deg +-25; assumed), stitched along time with a gap at each seam, hours relabelled so they are
  increasing. `resample()` swaps in a fresh random set of shards (np.load from /share, then device_put).
- `lagged(truth, 24)`: the persistence forecast as a view: same `uv`, `hours + 24`. No copy.
- `draw_missions(pool, n, key)`: start time uniform over all valid starts in resident shards (never crossing a
  seam), station lat U(-10, 10), lon U(0, 360). Episodes are therefore sampled uniformly over time across years.
- `balloongym/sim/qrdqn.py:make`: `start(key, wind, missions)` and `run(carry, key, steps, wind, missions)`
  take the field and missions as arguments (same shapes each swap, so no recompile).
- `balloongym/train.py:train_qrdqn_pool(task, pool, valid_wind, valid_missions, steps, swap_every)`: swap the
  resident shards and redraw 2048 missions every `swap_every` (default 4M transitions, about 5 min); validate on
  the 128 2021 launches every 5000 vector steps; save `params_best.npz`, `params_last.npz`, `curve.jsonl`.
- `scripts/train_transfer.py --source {era5,gen,gen4x,ble,cbottle,gp} --years N --seed S --steps 312500 --out D`.
- Sigma: `StationEnv.build` computes the forecast-error size from the training source; at test it is computed
  from 2022. The measured kernel (from ERA5, Nov 18) is the same for every source. Both are fixed knobs; a
  source whose forecast errors differ from ERA5's pays for it at test, which is part of what is measured.

**Training length: 40M transitions per run (fixed across sources and data sizes).** Matches every QR-DQN number
so far. Caveat (measured): best validation came at 36-40M in all 5 r2-C seeds, so 40M is not clearly
converged. See decision 2.

**Seeds: 10 per main source, 5 per ERA5 data-size point** (locked design). The training seed sets the network
init, exploration, shard sampling and mission draws.

**Knobs (Tuning Playbook classes):**
- Scientific: training source; ERA5 years (1, 3, 6, 13).
- Nuisance: training seed; checkpoint selection (best on 2021 vs last); which launches are in the test set.
- Fixed: QR-DQN setup C and 40M transitions; envs 128; BLE observation and reward; measured kernel; 24 h
  persistence forecast; kinematic balloon; 48 h episode, 50 km radius, +-10 deg launches; training format
  (1 deg, 6-hourly, 18 levels) for every source; test format (decision 6).

## 3. Run matrix and compute

| Group | Runs | GPU-h each (Ada/A6000, 40M) | GPU-h |
|---|---|---|---|
| ERA5 2007-2019 (13 y), generator matched, BLE winds, raw cBottle, random GP: 10 seeds each | 50 | ~1 | 50 |
| Generator 4x stretch, 10 seeds | 10 | ~1 | 10 |
| ERA5 1, 3, 6 years, 5 seeds each (13 y shared with row 1) | 15 | ~1 | 15 |
| **Training total** | **75** | | **~75** |
| QR-DQN scoring: 75 policies x (test + own) x 384 launches, CPU 4 cores | 150 | ~0.2 CPU-h | ~30 CPU-h |
| Reference controllers on 2022: 4 x 384 launches, CPU 4 cores (32 launches took 7-8 min, measured) | 4 | ~1.5 (x2 if 0.25 deg, assumed) | ~6-12 CPU-h |

The 1 GPU-h per run is measured on a 240 h record; on a pool the per-step cost should be similar (the gather is
per balloon, not per grid point), plus swaps and a 2x larger validation set (assumed, +10-20%). Check in the
smoke run.

**Planners "using a source":** MPC plans on the test day's forecast and readings, so no training source enters
it; a planner cannot meaningfully "use" a generated week of other weather. The only source-dependent thing in
MPC is its tuning (horizon, error kernel). Recommendation: planners are source-independent reference rows; an
optional "MPC tuned on source" (horizon from {3, 6, 12, 24 h} and the kernel fitted on each source, chosen on the
source, scored on 2022) is priority 6 below.

**Available GPUs (measured today):**
- `dean`: dean-compute-02 (4 RTX 6000 Ada) has all 4 GPUs taken by Shaurya's `cb-*` generator jobs right now;
  dean-compute-01 (one 3090, 24 GB).
- `default_partition`: account `dean`, QoS `normal`, no per-user limit found; dozens of A6000 / Ada / L40S /
  A100 / H100 nodes, many "mixed". **PreemptMode=REQUEUE, PriorityTier 10 vs owner partitions 20**: jobs can be
  killed and requeued when owners need their nodes. Hour-long runs restart cleanly with `--requeue`.
- With 8 GPUs at once (assumed), 75 GPU-h is about 10 h of wall time; with only dean's 4, about 19 h.

Submission (one array, tasks map to (source, years, seed); GPUs of at least 24 GB):
```
sbatch --array=0-74%16 --partition=default_partition,dean --requeue --gres=gpu:1 \
  --cpus-per-task=8 --mem=64G --time=4:00:00 jobs/train_transfer.sbatch
```
(If the scheduler places jobs on 11 GB cards, resubmit with explicit types, e.g. `--gres=gpu:nvidia_rtx_a6000:1`.)

## 4. Cut-down that fits by Dec 16, in priority order

1. Evaluation script, 2022 test records, and the 4 reference rows on 384 launches (CPU only).
2. QR-DQN ERA5-13y vs generator-matched, 5 seeds each (10 GPU-h). This is the claim.
3. + random GP, raw cBottle, BLE winds, 5 seeds each (15 GPU-h).
4. ERA5 1, 3, 6 years, 3 seeds each (9 GPU-h); with point 2 this is the scaling curve.
5. Raise to 10 seeds (rows 2-3) and add generator 4x stretch (35-45 GPU-h).
6. MPC tuned per source; 80M-transition runs; mid-latitudes.

Points 1-4 are about 34 GPU-h: about a day on 4 GPUs.

## 5. Figures and tables

- **Table 1 (main):** rows = training source (ERA5 13 y, generator, generator 4x, BLE, raw cBottle, GP) plus the
  four reference rows. Columns: 2022 TWR50 mean [95% CI, hierarchical bootstrap], IQM over runs, own-source
  TWR50, gap, P(generator > row) with CI.
- **Fig 1:** 2022 TWR50 per source, points with 95% CIs, reference controllers as horizontal lines.
- **Fig 2 (why a generator):** TWR50 vs training years, log x: ERA5 1/3/6/13 and the generator at 13 and 52
  year-equivalents; own-source score dashed on the same axes so the gap is visible.
- **Fig 3:** validation (2021) TWR50 vs transitions, mean and 95% CI over seeds, per source.
- **Fig 4:** performance profiles: fraction of (run, launch) pairs with TWR50 > tau, per source (rliable).
- **Table 2 (appendix):** per-season (DJF/MAM/JJA/SON) TWR50; best-vs-last checkpoint; compute per run.
- **Table 3 (appendix):** setup, with the knob classes above and the seed/launch protocol.

## 6. Statistical reporting

Following Agarwal et al. 2021 (rliable) and Patterson et al. 2023 ("Empirical design in RL"), cited:
- Report means and IQM with 95% bootstrap CIs, never mean +- sd alone; sd across seeds in the appendix.
- Two sources of noise, both in the interval: training seeds (resampled as runs) and test launches (resampled
  within month). `stats.hier_bootstrap` does both; rliable's run-level intervals are shown as well.
- Source comparisons are paired on the same 384 launches; report the difference with its CI and rliable's
  probability of improvement.
- No max over seeds; every run counts. Hyperparameters are fixed across sources (setup C, chosen in November on
  the July 2021 validation set, before any of these sources existed); say so.
- State the protocol before the runs: the number of seeds, launches, the checkpoint rule, and the test set
  untouched until the final scoring.

## 7. Schedule

| Day | Work | Needs from other workstreams |
|---|---|---|
| Sat Dec 13 | `pool.py`, `qrdqn.make` refactor, `train_qrdqn_pool`, `train_transfer.py`; unit test: pool training on the existing 2021 weekly records reproduces about 0.3 validation in a 5M smoke run | none |
| Sun Dec 14 | `evalset.py`, `eval_transfer.py`, `stats.py`; smoke run of the full pipeline (2 sources x 1 seed x 2M); submit ERA5 13 y and 1/3/6 y and GP runs | ERA5 2007-2019 coarse shards; 2021 validation shards; GP shards (wind-records) |
| Mon Dec 15 | reference controllers on 2022; generator, cBottle, BLE runs as their shards land; score finished runs | 2022 test records (wind-records); generator matched + 4x shards (generator); BLE and cBottle shards |
| Tue Dec 16 | score everything; figures and tables; noon cut-off: whatever has finished is in, per section 4 | none |
| Wed Dec 17 | draft to Yujin and Vinamr | |

## 8. Risks

1. **Generator samples shorter than 84 h** cannot host an episode with a 24 h persistence forecast. Needs
   confirmation from the generator workstream now; fix is to chain samples autoregressively.
2. **No free dean GPUs** while the generator fix runs; `default_partition` is preemptible. Mitigation:
   `--requeue`, hour-long jobs, `params_best` written each validation.
3. **Pool refactor bugs** (seams, hour relabelling, missions crossing a seam). Mitigation: a test that flies coast
   on a stitched pool and on each shard alone and gets the same TWR50.
4. **Flat scaling curve:** at 40M transitions even 1 year of ERA5 may be enough, so "ERA5 is limiting" may not
   show. Then report it honestly and lean on the gap; 80M runs for ERA5 1 y and 13 y are the check (priority 6).
5. **Undertraining confound:** validation still rising at 40M (measured). Equal budgets keep the comparison
   fair, but absolute numbers are budget-specific; say so.
6. **Resolution mismatch:** training at 1 deg 6-hourly, testing at full detail. Same for every source, so the
   comparison is fair; the ERA5-coarse-to-full gap is itself a finding.
7. **Memory:** 13 years at 1 deg, fp32, +-25 deg is about 40 GB (assumed arithmetic), and 52 years about 160 GB,
   which is why the pool keeps about a year resident instead of the whole set.
8. **BLE winds** depend on getting BLE's generator into our record format (wind-records); if late, BLE drops to
   priority 5.

## 9. Decisions for Shaurya (recommendation first)

1. **Agent:** QR-DQN setup C only; no PPO. *Recommended.*
2. **Training length:** 40M transitions for all runs (about 1 GPU-h), with 80M only as a check on ERA5 1 y and
   13 y if time. *Recommended* over 80M for everything (doubles the budget).
3. **Seeds:** 10 per main source, 5 per data-size point; 5 everywhere in the cut-down.
4. **Region:** tropics +-10 deg only. Mid-latitudes later.
5. **Test set:** 384 launches, 32 per month of 2022; validation 128 launches over 2021.
6. **"Full detail" test grid:** native 0.25 deg hourly as weekly records (about 8.5 GB each at +-25 deg,
   assumed) if wind-records can deliver by Dec 15 noon; otherwise 1 deg hourly monthly (about 4 GB). *Recommend*
   committing to 1 deg hourly now unless 0.25 deg is already being built.
7. **Planners:** reference rows only; "MPC tuned per source" only at priority 6.
8. **Checkpoint:** best on 2021 (locked), last checkpoint reported as sensitivity.
9. **Compute:** use `default_partition` (preemptible) on top of `dean`. *Recommended*: otherwise the full matrix
   doesn't fit this week.
10. **Training pool:** about one year of shards resident, resampled every 4M transitions. *Recommended* over
    putting all the data on the GPU (does not fit for 13 y at 1 deg, nor for the 4x stretch).
