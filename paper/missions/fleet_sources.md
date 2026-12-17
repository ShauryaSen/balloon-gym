# Training weather on fleet area coverage (fleet4, 2021 validation)

Does the source of training weather change how well the learned fleet controller does on area coverage?
Pre-registered in paper/EXPERIMENTS.md ("Training weather on fleet area coverage · fleet4") before any job ran.
Weather is historical ERA5 reanalysis for scoring, not real flight. 2022 was not read or scored.

![sources](fleet_sources.png)

## Setup

- Fleet3's code and settings unchanged; only the training files differ. Area coverage, pilot-default parameters
  (assumed, not tuned): 4 balloons, 500 km disk, 48 h, 100 km footprint, 25 km cells.
- Fleet PPO, 2,000 iterations of 64 fleet episodes, seeds 1–5 per source. The 3-window sources train on 39,936
  launches (13,312 per window). Fitted random wind trains on 3,072 (128 per window, fleet3's per-window count). This
  was amended before any result to keep within the GPU budget (ledger). So that arm also differs in launches per
  window, a confound.
- Score: time-mean share of the region covered on the 128 ERA5 2021 validation launches, best 2021 checkpoint
  of 40 (fleet3's rule), re-scored in float64. All controllers fly the same launches.

## Results (measured, 2021 validation, 128 launches)

| Training weather | Windows × launches | Seeds 1–5 (best checkpoint) | Mean ± SD | Last checkpoint, mean ± SD | Mean of last 10 evals ± SD | Learned − steer, paired | Station keeping 2021 (h) |
|---|---|---|---|---|---|---|---|
| ERA5 limited (2019) | 3 × 13,312 | 0.106, 0.108, 0.106, 0.105, 0.107 | 0.106 ± 0.001 | 0.105 ± 0.001 | 0.105 ± 0.002 | -0.004 | 13.98 |
| calibrated cBottle | 3 × 13,312 | 0.082, 0.085, 0.083, 0.079, 0.086 | 0.083 ± 0.003 | 0.082 ± 0.003 | 0.082 ± 0.003 | -0.027 | 13.30 |
| fitted random wind | 24 × 128 | 0.079, 0.105, 0.084, 0.083, 0.083 | 0.087 ± 0.010 | 0.085 ± 0.009 | 0.085 ± 0.010 | -0.023 | 12.96 |
| cBottle original | 3 × 13,312 | 0.087, 0.091, 0.093, 0.084, 0.095 | 0.090 ± 0.005 | 0.087 ± 0.002 | 0.087 ± 0.004 | -0.020 | 8.11 |
| *reference: ERA5 archive (fleet3)* | 312 × 128 | 0.109, 0.107, 0.095, 0.107, 0.108 | 0.105 ± 0.006 | | | | 14.02 |
| drift (no control) | | | 0.068 | | | | |
| steer (hand-written) | | | 0.110 | | | | |

Per-seed best iteration: ERA5 limited (2019) 1000, 1600, 900, 1950, 1950; calibrated cBottle 750, 600, 850, 450, 1400; fitted random wind 500, 500, 1700, 200, 1250; cBottle original 400, 200, 1400, 1600, 800.

## Pre-registered check

- Pooled seed SD (four sources, best checkpoint): 0.0058. Threshold = 2 × SD = 0.0116.
- Gaps between source means, largest first: ERA5 limited (2019) vs calibrated cBottle 0.0233 (exceeds); ERA5 limited (2019) vs fitted random wind 0.0195 (exceeds); ERA5 limited (2019) vs cBottle original 0.0165 (exceeds); calibrated cBottle vs cBottle original 0.0069; calibrated cBottle vs fitted random wind 0.0038; fitted random wind vs cBottle original 0.0030.
- Verdict rule: met (3 of 6 pairs exceed 2 × SD).
- Ordering by fleet coverage: ERA5 limited (2019) > cBottle original > fitted random wind > calibrated cBottle. Station keeping: ERA5 limited (2019) > calibrated cBottle > fitted random wind > cBottle original. Different order.

## Reproduce

Cluster (Unicorn), snapshot `~/balloongym-transfer/fleet4` (fleet3 code byte-for-byte plus `scripts/fleet4_*` and `sets/`):

```bash
sbatch -p gpu,default_partition --requeue --array=1-4 --gres=gpu:nvidia_rtx_6000_ada_generation:1 \
  --cpus-per-task=10 --mem=40G --time=04:00:00 scripts/fleet4_seeds.sh   # tasks 1-3
BG_MISSIONS=3072 sbatch --export=ALL ... --array=4 scripts/fleet4_seeds.sh   # gp_fitted_24, same flags
sbatch -p default_partition --cpus-per-task=6 --mem=24G --time=02:00:00 scripts/fleet4_valid.sh
python scripts/fleet4_collect.py ~/balloongym-transfer > fleet_sources.json
```

Locally: `python paper/missions/fleet_sources.py` writes this file and `fleet_sources.png` from `fleet_sources.json`
(and fleet3's `fleet_baselines.json` for the archive reference). Runs: `/share/dean/sps252/balloongym-transfer/fleet4/runs`.
