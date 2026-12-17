# Station keeping in four 2021 weather windows

[Vector figure](station.pdf) · [PNG](station.png) · [Scores](twr50.csv) · [Paired differences](paired.csv) · [Flight counts](flights.csv)

**Figure key.** Each marker averages 32 tropical launches at 00:00 UTC on the 16th of the indicated month in 2021. The dark line and number are the equally weighted mean of the four dates. The vertical axis is the percentage of the 48-hour flight spent within 50 km of launch (TWR50). The markers show variation across dates. Four starts in time do not establish year-round performance.

- **A.** The planner sees a subset of the 18 historical wind levels, always including the top and bottom. Intermediate values are interpolated. The simulator still flies through all 18 levels. No onboard readings enter the plan.
- **B.** Drift holds altitude. The other controllers use the same 12-hour planner (MPC), updated every 72 minutes. Day-old wind means the historical wind shifted back 24 hours. The correction uses one local measurement every 18 minutes and error correlations fitted on eight other weather windows. The typical error size is estimated from the current record. Perfect wind is a reference for this planner.
- **Shared conditions.** One balloon, no power model, 1.1 km climb limit per three hours, 960 three-minute moves, launches between 10°S and 10°N. All simulations use hourly ERA5 winds sampled every 2° at 18 heights. Each source record spans 240 hours. Every launch starts at its first hour. These are historical simulations, distinct from the later BalloonGym runs with varying launch times.

## Data checks and interpretation

The four runs contain 9,856 rows for the common conditions. The extractor confirms that drift and perfect-wind scores repeated across three groups agree at each launch. Collapsing those repeats gives 9,344 flights over 73 conditions, 32 launches per date and four dates. Each row of `flights.csv` records the date, seed, coordinates in degrees and the **number of moves inside 50 km** under each condition. Divide by 960 for the fraction. Counts are recovered by rounding the stored fraction times 960 after checking numerical precision.

Pair controllers within each date and launch. Seeds 13, 24, 26, 30 and 31 change location across dates. The [launch sampler](../../balloon_sim/task.py) checks a downwind destination against the latitude limits even though station keeping ultimately targets the launch point. The same site and station were verified across all conditions **within** each date and seed. Avoid treating the 128 launches as independent weather samples.

- `twr50.csv` gives percentages for each date and the overall mean, plus mean hours within range.
- `paired.csv` gives condition A minus B in hours for each date, then mean hours and percentage points over all dates. For example, onboard correction adds 5.38 hours on average, ranging from 3.02 to 6.75 hours across date means.
- `coast` means drift. `truth` supplies all 18 exact wind levels. `forecast_blind`, `forecast_assumed` and `forecast_measured` use day-old winds with no correction, a preselected correction model or the fitted correction model, respectively.
- `levels:n` retains n heights, except that one level averages all heights. `frames:k` keeps every kth hour. `grid:k` keeps every kth grid point. `model@x` denotes an error pattern scaled to x m/s per wind component. The prefix `on/` adds readings with a correction fitted separately for that pattern. [Run definitions](../../balloon_sim/fidelity.py) and [simulation script](../../scripts/run_fidelity.py).

## Reproduction

Run from the repository root with NumPy and Matplotlib installed. The default uses the included CSV and requires no cluster access.

```sh
python paper/evidence/station.py
```

To reconstruct the CSV from source logs, use `python paper/evidence/station.py --refresh`. This reads the July files `results/rows-fidelity-2026-11-17.jsonl` and `results/rows-{errors,readings,readings-on}-2026-11-18.jsonl` locally. It reads the other dates by SSH from `unicorn:~/balloon-sim/results/fidelity-{ladders,errors,readings,readings_on}-2021-{04,09,10}-16/rows/*.jsonl`. The additional July-only conditions are excluded. The script checks settings, pairings, duplicated references and completeness before replacing the CSV.
