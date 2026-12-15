# Does each training source contain the wind structure a balloon steers with?

Evidence for the section "Winds at 18 stratospheric heights". A balloon steers only by changing height, so this
measures, per vertical column of the 18 record levels (14.3–20.2 km):

- how many directions are on offer;
- how wind changes between adjacent levels;
- where u and v reverse;
- how much the wind changes in 24 h (each source's forecast is its own wind 24 h earlier);
- whether generated winds jump where 66-hour cBottle blocks join.

No controller result, transfer score or 2022 record was read. All five sources are complete: January, April and
July 2019. The cBottle files are from jobs 981080, 981102 and 981104, finished at 17:47, 18:56 and about 20:00 ET
on Dec 14.

## Yardstick

The yardstick is ERA5 2021 on the same calendar windows (16–26 January, April and July), from the validation
records. 2021 is held out from every training source: limited ERA5 uses 2019, the archive arm 2007–2019, and the
tuned cBottle was fine-tuned on ERA5 2007–2019. 2021 is used only to pick checkpoints, never to fit weather. 2022
is the test year and is not touched.

One year is one phase of the quasi-biennial oscillation (QBO), so the year-to-year spread comes from the ERA5
archive window starting nearest the 16th of the same month in each of 2007–2019 (13 years). Those windows are in
the tuned model's and the archive arm's training data, so they give the spread of real weather, not a held-out
score.

## Domain and definitions

- **Launch band**: |lat| ≤ 10°, where station-keeping launches are drawn (`v2/balloongym/tasks.py`). This is the
  primary domain. Results for the whole 30°S–30°N record are in `stats.json` (`bands.full`) and the `*_30deg`
  figures.
- Every 1° column at all 41 six-hourly times, weighted by cos(latitude).
- **Opposing winds**: the column has two levels whose bearings differ by more than 90°, both at ≥ 5 m/s. This is
  windeval's `opposing_wind_fraction`, after Schuler et al. 2025. The share is over columns with at least one pair
  of fast levels. Counting the remaining columns as not opposing lowers original cBottle by 1.5 points and changes
  every other source by ≤ 0.3 points.
- **East–west / north–south reversal**: the column has both signs of u (or v) at some level.
- **Headings**: share of 36 headings (10° apart) in which some level gives ≥ 2 m/s of headway.
- **Compass sectors**: how many of 8 sectors (45°) hold a level with ≥ 2 m/s of wind.
- **Adjacent-level change**: |V(l+1) − V(l)|.
- **24-h change**: |V(t) − V(t − 24 h)|, the size of the forecast error each source trains with.
- **Joins**: the mean 6-h change |V(t+1) − V(t)| across steps 66→72, 126→132 and 186→192 h. It is divided by
  the mean of the non-join steps at the same time of day, because ERA5 has a daily cycle.
- **Intervals** (measured): 95% Poisson bootstrap over clusters of one day × 30° longitude in each window, 1,000
  draws. There are 120 clusters per window in the launch band. The intervals describe sampling inside the given
  windows only. Differences against ERA5 2021 use independent draws. The year-to-year range is the larger
  uncertainty.

## Results: January, April and July, launch band (all measured)

Three 240-h windows per source, each 41 times × 21 × 360 columns. "Δ vs 2021" is the source minus the yardstick
with its 95% interval. The last row is the range of 13 yearly values from ERA5 2007–2019, each pooling the same
three months.

| Source | Opposing winds | Δ vs 2021 (points) | East–west reversal | North–south reversal | Headings ≥ 2 m/s | Compass sectors | Adjacent-level change (m/s) | 24-h change (m/s) |
|---|---|---|---|---|---|---|---|---|
| **ERA5 2021 (yardstick)** | **72.3% [70.3, 74.2]** | — | 80.3% | 96.5% | 86.8% | 4.57 | 2.86 | 6.32 |
| ERA5 limited (2019) | 70.7% [68.5, 73.1] | −1.5 [−4.6, +1.5] | 77.8% | 97.1% | 85.7% | 4.49 | 2.80 | 6.34 |
| GP random wind | 96.3% [96.0, 96.5] | +24.0 [+22.0, +26.0] | 98.4% | 91.7% | 94.3% | 5.01 | 3.03 | 10.09 |
| cBottle original | 15.2% [13.6, 17.0] | −57.0 [−59.7, −54.5] | 36.9% | 40.7% | 55.5% | 2.08 | 0.62 | 3.77 |
| **cBottle tuned** | **34.7% [32.4, 36.7]** | **−37.6 [−40.6, −34.8]** | 53.9% | 74.3% | 70.0% | 3.25 | 2.59 | 5.40 |
| ERA5 archive, 78 windows in these months | 69.7% [69.3, 70.1] | | 77.4% | 97.2% | 85.4% | 4.46 | 2.75 | 6.35 |
| ERA5 2007–2019, yearly range | 61.6–77.6% | | 66.9–82.4% | 96.8–98.4% | 81.4–87.7% | 4.11–4.64 | 2.65–2.88 | 5.91–6.54 |

Over all twelve months, the archive arm's 312 windows give 69.9% opposing against 72.1% for the twelve 2021
windows.

### Per month, with ERA5 years in a similar QBO state

"Upper u" is the mean u over the top three levels (19.4–20.2 km), which follows the QBO. The analog years are the
ERA5 years 2007–2019 whose same-month window has upper u within 5 m/s of the source's.

| Month | Source | Upper u (m/s) | Opposing | ERA5 analog years | Their opposing range | ERA5 2021 |
|---|---|---|---|---|---|---|
| Jan | cBottle tuned | −10.3 | 37.6% | 2008, 2013, 2015 | 61.1–76.3% | 70.9% |
| Apr | cBottle tuned | −1.8 | 35.5% | 2012, 2016, 2018 | 71.6–79.8% | 77.5% |
| Jul | cBottle tuned | −14.8 | 31.0% | 2015, 2016, 2018 | 45.7–68.0% | 68.3% |
| Jan | cBottle original | +1.9 | 23.3% | 8 years | 63.1–81.9% | |
| Apr | cBottle original | −2.5 | 15.4% | 2010, 2012, 2016, 2018 | 71.6–84.6% | |
| Jul | cBottle original | −21.5 | 7.9% | 2010, 2016 | 38.2–45.7% | |

## What it means for steering

1. **Directions.** In every month, tuned cBottle offers a balloon about half the opposing-wind columns of ERA5:
   31–38% against 68–78% in 2021 and 62–78% across 13 years. It stays below even the ERA5 years that share its
   QBO state. It covers 3.3 compass sectors against 4.6, and 70% of headings against 87%.
   - North–south reversal is the steadiest miss: 73–75% of columns in each month against 94–98% in ERA5.
   - Original cBottle is worse, at 15% opposing and 2.1 sectors. Its band is a straight-line interpolation between
     50 and 200 hPa, which traces a line in (u, v). It reverses v in only 41% of columns.
   - Tuning recovers about a third of the gap, from −57 to −38 points.
2. **The 12-sample check, done properly.** The earlier check found 44% (tuned) vs 66% (ERA5). On every
   launch-band column of the three windows it is 34.7% [32.4, 36.7] vs 72.3% [70.3, 74.2]. July alone gives
   31.0% [27.4, 34.6] vs 68.3% [65.3, 71.0], a gap of −37.3 [−41.7, −32.9]. Over the whole ±30° record the figures
   are 22.1% vs 49.8%, so the domain must be stated with the number.
3. **Shear has the right size but the wrong shape.** Mean adjacent-level change is 2.59 m/s for tuned against
   2.86 for 2021 and 2.65–2.88 across years. ERA5 peaks near 16.5 km, where u most often changes sign. Tuned
   cBottle is jagged from level to level, with 4.2 m/s between the two lowest levels in July.
   - Its v sign changes stay at about 13% at every height, while ERA5 rises from about 8% low down to 18% above
     17 km (`altitude_*.png`).
   - The tuned model generates the levels one at a time. Level-to-level noise appears to take the place of
     turning with height.
   - Original cBottle has 0.62 m/s, a quarter of ERA5.
4. **24-h change (forecast error).** Tuned (5.40 m/s) and original (3.77) cBottle sit below ERA5 2021 (6.32) and
   below the yearly range (5.91–6.54). Training forecasts are therefore easier than at test. GP is far above, at
   10.1 m/s, so its day-old forecast is worse than any real one. Both ERA5 training sources match.
5. **Joins are measurable but small.** Over three months the 6-h change across a join is 1.047 [1.031, 1.063]
   times the same-hour steps for tuned (per join 1.054, 1.057, 1.029). For original it is 1.053 [1.031, 1.075].
   ERA5 controls on the same steps give 1.001 and 0.997, and GP 0.989. That is about 0.15–0.2 m/s on a 3.5 m/s
   step, visible as peaks at 72, 132 and 192 h in `joins_jan_apr_jul.png`. July alone could not resolve it (1.03,
   interval touching 1.00). The export's own RMS check agrees: 1.02–1.06 per month and variant.
6. **GP and the ERA5 sources.** GP has opposing winds almost everywhere (96%) because its fixed mean wind turns u
   from +12 to −10 m/s with height. Its north–south reversal (92%) is close to real. Limited ERA5 2019 and the
   archive sit inside the ERA5 year-to-year range on every column measure.

## Files

- `stats.py`: compute (one cache per record) and report (bootstrap, stats.json, figures). `run.sh` runs both.
- `stats.json`: every number above, by band (`launch`, `full`) and month set (`jul`, `jan_apr_jul`,
  `all_months`). It holds per-window values, altitude profiles with intervals and quantiles, distributions,
  differences against 2021, ERA5 per-year values (`ERA5 year-to-year ...`), QBO analogs (`qbo_analogs`) and joins.
- Figures (png + pdf). The suffix `jan_apr_jul` is primary, `jul` is July only, and `_30deg` is the whole record.
  - `columns_*`: column measures per source with intervals, single windows and the ERA5 yearly range.
  - `altitude_*`: profiles by height.
  - `distributions_*`: largest angle between levels, headings and compass sectors.
  - `joins_*`: 6-h change per step, with joins marked.

## Reproduce

From the repository root. This uses the Unicorn alias `unicorn` and Python `~/envs/cbottle/bin/python` with
NumPy 2.5 and Matplotlib.

```sh
scp paper/generator/stats.py paper/generator/run.sh unicorn:~/gen-stats/
ssh unicorn 'cd ~/gen-stats && mkdir -p logs && sbatch run.sh compute'   # CPU only, dean-compute-02, ~8 min x 8 CPUs
ssh unicorn 'bash -lc "cd ~/gen-stats && bash run.sh report"'           # login node, ~2 min, <0.5 GB
rsync -a unicorn:gen-stats/out/ paper/generator/
```

`compute` must run on dean-compute-02, because the archive pool is only on its local `/scratch`. It skips records
already cached with the same size and mtime. It reads 507 records:

- 12 windows from 2021 and 12 from 2019;
- 3 GP windows;
- all 474 archive windows (the 312 training windows plus the window nearest the 16th);
- 6 cBottle files.

Job 983137 took 8.4 min on 8 CPUs (1.1 CPU-hours). The six cBottle files were then added on the login node with
`stats.py compute --cache cache --workers 2 <files>`, about 2 min each.

## Caveats

- **One generated window per month.** Each cBottle source has one sample per date, so each month is a single QBO
  draw. The intervals cover sampling within that window, not another draw from the generator. The analog table
  is the fairest check available. The tuned model falls short in all three months.
- **ERA5 is a reconstruction**, regridded to 1°, not observation. It misses many north–south reversals seen by
  radiosondes (see the main text). The yardstick is "like ERA5", not "like the real atmosphere".
- **The intervals are optimistic.** Clusters of one day × 30° longitude are not independent, because tropical
  stratospheric winds are zonally coherent. The yearly range is the honest scale.
- **No claim about controllers.** These statistics do not show that one source trains a better controller. They
  were computed without looking at any transfer score.
