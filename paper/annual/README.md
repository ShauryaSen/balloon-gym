# July 2021 controllers on the 2022 annual test

**Result (measured).** Over 384 matched 48-hour launches, the time within 50 km was 6.66 h for the controllers trained with 2 wind levels, 10.02 h with 6 and 10.87 h with 18. Coast, which never changes altitude, stayed 2.72 h.

| Controller | TWR50 (%) | Hours of 48 | Five runs, TWR50 (%) |
|---|---|---|---|
| Coast | 5.66 | 2.72 | one fixed rule |
| 2 levels | 13.87 | 6.66 | 13.57 to 14.39 |
| 6 levels | 20.87 | 10.02 | 18.47 to 22.13 |
| 18 levels | 22.65 | 10.87 | 22.30 to 23.00 |

| Paired difference, hours | Fixed months, 95% | Resampled months, 95% |
|---|---|---|
| 6 − 2: +3.36 | 2.50 to 4.21 | 2.10 to 4.78 |
| 18 − 2: +4.21 | 3.45 to 5.00 | 2.90 to 5.58 |
| 18 − 6: +0.86 | 0.25 to 1.57 | 0.02 to 1.74 |

- **18 versus 2 is clear in these data.** The difference is positive in all 12 months and in all 25 pairings of the five runs.
- **18 versus 6 is small.** It is also positive in every month and run pairing, but its size ranges from 0.20 to 2.83 h by month and the month-resampled interval nearly reaches zero. Drawing training seeds separately for each condition, instead of sharing seed numbers, gives −0.03 to 1.80 h with months resampled (reproduced by analyze.py).
- **July to September are low for all three trained settings.** 18 levels averaged 1.3 to 2.5 h more than coast there, against 7.6 to 12.9 h in the other months. These runs do not say why.

## Files

- [steps.csv](steps.csv): one launch per row. Each controller column counts the ticks, of 960 three-minute moves, that end within 50 km. TWR50 is ticks / 960 and hours are ticks / 20.
- [analyze.py](analyze.py): run `.venv/bin/python paper/annual/analyze.py` from the repository root (NumPy, Matplotlib). It needs only `steps.csv` and rewrites the three outputs below.
- [annual.tex](annual.tex): booktabs table, label `tab:annual`, as a complete document. `main.tex` does not include it; to use it there, copy the `table` environment (`main.tex` already loads `booktabs`).
- [hours.pdf](hours.pdf), [hours.png](hours.png): overall and monthly hours.
- [results.csv](results.csv): unrounded means, intervals, run means and monthly means.

**Suggested caption.** Time within 50 km of the launch site during 48-hour flights in 2022 ERA5 weather. Left: all 384 launches. Small dots are the five training runs; large marks and bars are means with 95% bootstrap intervals conditional on the months. Right: means over 32 launches and five runs for each ten-day window.

## Intervals

Both use 20,000 percentile-bootstrap draws (NumPy seed 2022), and every controller reuses the same draws.

- **Fixed months:** draw 32 launches with replacement inside each month, and five training seeds with replacement. Seed numbers are shared across the 2, 6 and 18 conditions, as in [the earlier comparison](../transfer/README.md).
- **Resampled months:** first draw 12 months with replacement, then the above. This shows how much the result depends on which months were in the test. The months are not a random sample, and only one year is tested.

With five runs and twelve months, percentile intervals are likely somewhat narrow. They are not adjusted for multiple comparisons. The method was written after the scores existed.

## What flew, and how it was checked

- **Controllers.** QR-DQN with `layers=3`, `hidden=256`, learning rate 0.00005, 312,500 updates of 128 balloons (40 million transitions), training seeds 1–5 (checked in each run's `curve.jsonl` on Unicorn). 18 levels is `results/qrdqn/r2-C{1..5}`; 2 and 6 are `results/qrdqn/sweep/levels-{2,6}-s{1..5}`, all `params_best.npz`. Training used July 2021 ERA5 (see [training setup](../transfer/README.md)).
- **Test.** ERA5 2022, twelve 240-hour windows from the 16th, 32 launches each, 1° and six-hourly ([records](../weather/README.md)). Every controller flew the same launches in 18-level wind, with a day-old forecast and the error scale fixed at 3.2 m/s. The [evaluator](../../v2/scripts/transfer_eval.py) ran as Unicorn job 981381 (completed 14 December 2026).
- **Checks (14 December 2026).** All 6,144 counts, launch positions, altitudes and start times in `steps.csv` match `~/balloongym-transfer/reference/v1/july.jsonl` (SHA-256 `7cc9ece7…5332`). Its rows all record σ = 3.2 and the policy paths above. Launch seeds and start hours match [era5_test_coarse.json](../weather/era5_test_coarse.json), which equals the cluster manifest. `steps.csv` SHA-256 is `afc3cc2c…eb91a`.

## Limits

- This is a reference run, separate from the five-training-source experiment.
- Do not compare these hours with the [2021 transfer table](../transfer/README.md) or the pilot. The test grid, sampling interval, altitude coordinates and forecast error scale all differ.
- Training used 2° hourly winds and the test uses 1° six-hourly winds, so the change from 2021 to 2022 is not only a change of year.
- The 2, 6 and 18 level settings were chosen after seeing July 2021. Do not select further training settings on these 2022 results.
- ERA5 is reconstructed weather and the flights are simulated. This is not evidence about real flights.

Contains modified Copernicus Climate Change Service information (ERA5, 2021 and 2022). Neither the European Commission nor ECMWF is responsible for any use of this information.
