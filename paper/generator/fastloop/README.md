# Fast loop: which change to the training weather buys station-keeping hours?

A 6M-transition version of the setup C station-keeping run (about 15 GPU-minutes instead of 67 min plus a test),
judged only on the 2021 ERA5 validation launches. 2022 is never loaded or scored.

## Use (Unicorn login node)

    cd ~/balloongym-transfer/fast1
    scripts/fast_loop.sh NAME RECORD.npz ...        # seeds 1 and 2, waits, prints hours at 1M / 3M / 6M
    FAST_NOWAIT=1 FAST_SEEDS=1-4%3 scripts/fast_loop.sh NAME RECORD.npz ...
    python3 scripts/fast_report.py [NAME ...] [--json results.json]

`fast1` is a frozen copy of `v1` (balloongym and transfer_train.py byte-identical, `SHA256SUMS`) plus
`scripts/fast_*`. The run is `transfer_train.py --steps 46875 --eval-every 2000 --train-missions 2184`: same
launch draws, yesterday's wind as forecast, 3.2 m/s correction scale, the same 128 validation launches. Jobs run on
the shared `gpu` partition (preemptible, `--requeue`); a requeued attempt restarts in its own folder and only
finished runs (`trained.json`) are reported. GPU types vary (2080 Ti to A6000), so a fast run is not bit-identical
to the first 6M of the full run on the lab's Ada GPUs; it is statistically the same procedure.

"late" = mean of the five evaluations from 5.1M to 6.0M. It damps the ±0.7 h evaluation-to-evaluation noise and is
the number used for comparisons.

## Weather variants (`variants.py`, CPU, ~5 min per month)

All on the 2019-01/04/07-16 windows (the same months as the full runs). Waves = departure from the zonal mean;
covariance = 36 × 36 (18 levels × u, v) of the waves per latitude row, pooled over ±2 rows.

| Name | Weather |
|---|---|
| limited | ERA5 2019 (calibration) |
| gp | correlated random wind (calibration) |
| a | tuned cBottle as generated |
| b | tuned mean + tuned waves re-coloured to ERA5 2007–2019 wave covariance (same month, 13 years) |
| c1 | tuned zonal mean + ERA5 2019 waves |
| c2 | ERA5 2019 zonal mean + tuned waves |
| d | ERA5 2019 with its wave correlation (level × u, v) replaced by tuned's, ERA5 variances kept |
| e | ERA5 2019 slowed in time (cubic resampling) until its launch-band 24-h change equals tuned's |

`variants.py stats` computes launch-band (|lat| ≤ 10°) column statistics with `../stats.py` (opposing-wind share,
u and v reversal, adjacent-level change, 24-h change), pooled over the three months, in `colstats.json`.
`figure.py` draws `loop.png`.

Results and job ids: [experiment ledger](../../EXPERIMENTS.md), "Fast loop".
