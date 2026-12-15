# Why more training windows gave a worse controller

Question (Dec 14): with a fixed 40M-transition budget, station-keeping hours on the 2021 validation launches fall
once the training set passes about 24–72 windows, for ERA5 and for the fitted random wind alike. Is that weather,
or the trainer? Only 2021 validation is read here; 2022 is never loaded or scored.

## How the trainer uses windows (v1 `balloongym/train.py::train_transfer`, `sim/qrdqn.py`)

- All 128 balloons fly the same window. The window changes every episode (960 vector steps = 48 h), in a shuffled
  cycle without replacement. 40M transitions = 325.5 episodes, so with 312 windows each window is flown about once.
- Replay holds 2,000,000 transitions = 16.3 episodes, i.e. the 16 most recently flown windows.
- `--train-missions 2184` launches are split evenly over the windows (`transfer_seeds`). Each launch fixes a start
  place and a start time (one of 27 six-hourly start times in the 240 h window). At every reset each balloon picks a
  launch of the current window at random. Launches per window: 728 (3 windows), 91 (24), 30 (72), 15 (144), 7 (312).
  With 7, an episode's 128 balloons are ~18 copies each of 7 launches, and replay holds only ~112 distinct launches.

## Tests (cheapest first)

1. **Schedule and forgetting (measured, offline).** Up to 3M transitions (24 episodes) every arm with 24 or more
   windows has flown each window at most once, and replay holds the last 16 windows. The schedule is identical,
   yet GP 24 scores 12.6 h (5 seeds, 12.3–13.3) and GP 312 scores 10.4 h (5 seeds, 9.3–11.1). The two arms come
   from the same generator and differ only in launches per window (91 vs 7). ERA5 shows the same at 6M: 72 windows
   (30 per window) 13.7 h, 144 (15) 12.9 h, 312 (7, one seed) 11.7 h. Recency test (`recency.py`, evaluations
   after 4M): the correlation between per-month validation and the replay's share of that month (±1 month)
   is 0.03–0.10 for 144 and 312 windows (4 runs) and −0.05 to 0.05 for 24 and 72 windows. Forgetting is a
   small second-order effect and does not explain the 2 h gap.
2. **Launches per window (causal test, fast2, results pending).** 990486 cuts the 3-window ERA5 arm to 7
   launches per window (predicted to drop from 13.4 toward 11.7 if this is the cause). 990488 raises GP 312
   to 128 per window (predicted to rise from 10.1 toward GP 24's 13.0). 990490 runs ERA5 144 with 128 per
   window to 20M, to see whether the decline after 6M also goes away.
3. **Loading or switch bugs (code read, not measured).** Throughput is the same with 312 windows as with 3
   (about 0.6M transitions per minute). At a switch, all episodes end on time and are replaced with launches
   from the new window. The forecast is rebuilt per record. There is no normalisation state. The 24-window arm
   also overflows the 12-record cache and is the best arm, so cache misses cannot be the cause.
4. **Underfitting (measured, weak evidence against).** Training reward with many windows is no lower than with 3
   (0.90–0.93 vs 0.88–0.89 per step). GP 312 still rises late (10.9 h at 40M), but it starts below GP 24 already at 3M.

The figure, `windows.png`, shows (a) the 40M last quarter, (b) 6M against the number of windows and (c) 6M against
launches per window. The fast2 points are added when `curves_fast2.json` is extracted (`extract.py` on
`runs/fast2/*`).

## Files

- `scripts/extract.py`: compacts `runs/*/curve.jsonl` (validation rows, training reward and loss) to JSON.
- `scripts/recency.py`: forgetting test (per-month validation against the months in the replay window).
- `scripts/make_fast2.py`: how `fast2` was made from `fast1` (lazy launch drawing; `FAST_MISSIONS`, `FAST_STEPS`).
- `scripts/figure.py`: `windows.png` and `windows.json` from `curves_full.json` and `curves_fast2.json`.
