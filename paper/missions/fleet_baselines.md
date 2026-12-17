# Fleet task baselines (fleet3, Dec 15)

Baseline table for the two fleet tasks of the benchmark: fleet area coverage and targeted observation. Weather is
historical ERA5 reanalysis, not real flight. The 2021 numbers are validation launches, where the learned policy's
checkpoint was chosen. The 2022 numbers are the test, scored once per policy after every training setting and the
checkpoint rule were fixed and written in the ledger (paper/EXPERIMENTS.md, "Fleet baselines · fleet3").

![baselines](fleet_baselines.png)

## Setup

- **Controllers.** *Drift*: no control, each balloon holds its launch altitude. *Steer*: the hand-written hourly
  controller. It searches levels by predicting each balloon's 12 h track in the uncorrected 24 h persistence
  forecast. *Learned*: fleet PPO, one policy shared by the four balloons (fleet1 learner defaults, 2,000 iterations of
  64 fleet episodes). It is trained on the ERA5 archive, 312 ten-day windows from 2007 to 2019, with 128 launches per
  window. The best 2021 validation checkpoint (every 50 iterations) is scored. 5 seeds.
- **Task parameters (assumed, pilot defaults; not tuned).** 4 balloons launched on a 250 km ring inside a 500 km disk
  centred between 10S and 10N, 48 h flights. Area coverage: 100 km footprint on 25 km cells. Targeted observation:
  8 sites, each open 6 h in every 12 h, seen within 50 km.
- **Launches.** 2021: 128 launches on the twelve ERA5 2021 validation windows. 2022: station keeping's 384 test launches
  (12 months x 32). All controllers fly the same launches, so differences are paired by launch.
- **Launches per window.** The fleet trainer splits a fixed number of launch draws across the training windows. Its
  default (2,184) would give 7 per window at 312 windows, the flaw found in station keeping
  (paper/sources/windows). These runs use 39,936 draws, 128 per window.

## Results (measured)

Headline: area coverage = time-mean share of the region covered. Targeted observation = share of (site, open window)
slots observed. Drift and steer show the mean and the standard error over launches. Learned shows the mean ± SD
over 5 seeds, with each seed listed (seeds 1 to 5 in order).

| Fleet area coverage (time-mean share covered) | 2021 validation (128 launches) | 2022 test (384 launches) |
|---|---|---|
| drift | 0.068 (launch SE 0.002) | 0.069 (launch SE 0.001) |
| steer | 0.110 (launch SE 0.003) | 0.115 (launch SE 0.002) |
| learned, ERA5 archive, mean ± SD over 5 seeds | 0.105 ± 0.006 (seeds: 0.109, 0.107, 0.095, 0.107, 0.108) | 0.093 ± 0.005 (seeds: 0.092, 0.089, 0.101, 0.093, 0.093) |
| learned − steer, 2022, paired by launch | | -0.021 ± 0.005 (seeds: -0.023, -0.026, -0.013, -0.022, -0.022) |

| Targeted observation (share of site-window slots seen) | 2021 validation (128 launches) | 2022 test (384 launches) |
|---|---|---|
| drift | 0.051 (launch SE 0.004) | 0.048 (launch SE 0.002) |
| steer | 0.102 (launch SE 0.006) | 0.109 (launch SE 0.004) |
| learned, ERA5 archive, mean ± SD over 5 seeds | 0.063 ± 0.004 (seeds: 0.060, 0.065, 0.057, 0.067, 0.066) | 0.057 ± 0.002 (seeds: 0.056, 0.054, 0.060, 0.058, 0.058) |
| learned − steer, 2022, paired by launch | | -0.052 ± 0.002 (seeds: -0.053, -0.055, -0.049, -0.051, -0.051) |

Per-seed best iteration (2021): area 500, 1,700, 1,700, 1,150, 1,500; targets 450, 1,950, 750, 400, 950.
Last-checkpoint 2021 scores (not used for the test): area 0.108, 0.106, 0.095, 0.106, 0.106; targets 0.056, 0.064,
0.052, 0.062, 0.063.

![2021 validation curves](fleet_baselines_curves.png)

## Reading

- **Area coverage.** The learned policy beats drift by a wide margin in both years. On 2021 it is close to steer
  (mean paired gap −0.005; four seeds within 0.004, seed 3 learned slowly and ended at 0.095). On 2022 it falls
  0.021 below steer (paired, every seed between −0.013 and −0.026), while steer and drift hold their 2021 levels.
  So the near-parity on 2021 does not carry over to the test year. 2021 is also the year the checkpoint was chosen on,
  which biases its learned numbers upward slightly (best of 40 evaluations). The 2022 gap is the result to report.
- **Targeted observation.** As expected from fleet2, the learned policy is far below steer: 0.057 vs 0.109 on 2022
  (paired −0.052, SD 0.002 over seeds). It is only modestly above drift (0.048). The cause, measured in fleet2, is that a
  reactive policy network cannot reproduce steer's per-hour forecast search. Even imitation of steer's actions with
  the same network and observation reached about 0.065. No fix was attempted. Steer is the stronger controller on this
  task.
- **Archive vs the three-window pilot (2021 only).** With 128 launches per window the archive policies reach the same
  2021 level as fleet1's limited-ERA5 pilot (area 0.105 vs 0.106, targets 0.063 vs 0.065). This is one comparison
  on validation, not a weather-source result.

## Reproduce

Cluster (Unicorn), snapshot `~/balloongym-transfer/fleet3` (SHA256SUMS hash `322f26bb…`):

```bash
# training, 5 seeds per GPU job (128 launches per window, archive pool linked in fleet3/pool)
sbatch -p gpu,default_partition --requeue --gres=gpu:nvidia_rtx_6000_ada_generation:1 --cpus-per-task=10 --mem=40G \
  --time=03:00:00 scripts/fleet3_seeds.sh area full          # and: targets
sbatch -p default_partition --cpus-per-task=6 --mem=24G scripts/fleet3_valid.sh area   # 2021: learned, drift, steer
# 2022, once (params_best): transfer_fleet_score.sh <task> baselines | archive, with BG_ITERATIONS=2000
python scripts/fleet3_collect.py ~/balloongym-transfer > fleet_baselines.json
```

Locally: `python paper/missions/fleet_baselines.py` redraws `fleet_baselines.png/.pdf`, `fleet_baselines_curves.png`
and `fleet_baselines_table.md` from `fleet_baselines.json`. Runs and score rows are in
`/share/dean/sps252/balloongym-transfer/fleet3/{runs,scores}`.

## Limits

- Kinematic balloon, historical reanalysis, 48 h flights. Not real flights.
- Task parameters are the pilot's defaults and were not varied. Results may change with fleet size, footprint or
  site schedule.
- Steer is greedy and uses the uncorrected forecast. It is a strong reference, not an upper bound.
- One training source (the ERA5 archive). The 50-run weather-source comparison was dropped.
