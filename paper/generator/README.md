# Does each training source contain the wind structure a balloon steers with?

Evidence for the section "Winds at 18 stratospheric heights". A balloon steers only by changing height, so this
measures, per vertical column of the 18 record levels (14.3–20.2 km), how many directions are on offer, how wind
changes between adjacent levels, where u and v reverse, how much the wind changes in 24 h (each source's forecast
is its own wind 24 h earlier), and whether generated winds jump where 66-hour cBottle blocks join. No controller
result, transfer score or 2022 record was read.

**Status (Dec 14, 18:05 ET): July only for the cBottle sources.** January (job 981102) and April (981104) are
still generating; rerun the two commands under *Reproduce* when they land. Every other source has all three months.

## Yardstick

ERA5 2021 on the same calendar windows (16–26 January, April and July), from the validation records. 2021 is
held out from every training source: limited ERA5 uses 2019, the archive arm 2007–2019, and the tuned cBottle was
fine-tuned on ERA5 2007–2019. 2021 is used only to pick checkpoints, never to fit weather, and 2022 is the test
year and is not touched. One year is one QBO phase, so the year-to-year spread comes from the ERA5 archive window
starting nearest the 16th of the same month in each of 2007–2019 (13 years). Those windows are in the tuned
model's and the archive arm's training data, so they give the spread of real weather, not a held-out score.

## Domain and definitions

- **Launch band** |lat| ≤ 10°, where station-keeping launches are drawn (`v2/balloongym/tasks.py`). It is the
  primary domain. Results for the whole 30°S–30°N record are in `stats.json` (`bands.full`) and `*_30deg` figures.
- Every 1° column at all 41 six-hourly times, weighted by cos(latitude).
- **Opposing winds**: the column has two levels whose bearings differ by more than 90°, both at ≥ 5 m/s
  (windeval's `opposing_wind_fraction`, after Schuler et al. 2025). The share is over columns with at least one
  such pair of fast levels; counting the rest as not opposing changes no value by more than 0.0015.
- **East–west / north–south reversal**: the column has both signs of u (of v) at some level.
- **Headings**: share of 36 headings (10° apart) in which some level gives ≥ 2 m/s of headway.
- **Adjacent-level change**: |V(l+1) − V(l)|. **24-h change**: |V(t) − V(t − 24 h)|, the size of the forecast
  error each source trains with.
- **Joins**: the mean 6-h change |V(t+1) − V(t)| across steps 66→72, 126→132 and 186→192 h. It is divided by the
  mean of the non-join steps at the same time of day, because ERA5 has a daily cycle.
- **Intervals** (measured): 95% Poisson bootstrap over clusters of one day × 30° longitude in each window
  (120 clusters per window in the launch band, 1,000 draws). They describe sampling inside the given windows only.
  Differences against ERA5 2021 use independent draws. The year-to-year range is the larger uncertainty.

## Results, July, launch band (all measured)

Single 240-h window per source, 41 times × 21 × 360 columns. "Δ vs 2021" is the source minus the yardstick
with its 95% interval. The last column is the range over 13 ERA5 Julys from 2007–2019.

| Source | Opposing winds | Δ vs 2021 | East–west reversal | North–south reversal | Headings ≥ 2 m/s | Adjacent-level change (m/s) | 24-h change (m/s) |
|---|---|---|---|---|---|---|---|
| **ERA5 2021 (yardstick)** | **68.3% [65.3, 71.0]** | — | 75.4% | 97.8% | 85.1% | 2.88 | 6.37 |
| ERA5 limited (2019) | 74.6% [72.6, 76.6] | +6.3 [+3.1, +10.0] | 81.2% | 98.2% | 87.5% | 2.79 | 6.53 |
| GP random wind | 97.5% [97.2, 97.8] | +29.2 [+26.4, +32.1] | 99.2% | 91.9% | 95.0% | 3.04 | 10.41 |
| cBottle original | 7.9% [5.8, 10.0] | −60.4 [−63.8, −56.7] | 13.0% | 40.4% | 54.4% | 0.77 | 3.66 |
| **cBottle tuned** | **31.0% [27.4, 34.6]** | **−37.3 [−41.7, −32.9]** | 43.4% | 75.4% | 67.5% | 2.67 | 5.30 |
| ERA5 archive, 26 July windows | 63.9% [63.1, 64.7] | −4.4 [−7.3, −1.4] | 70.8% | 98.3% | 83.1% | 2.75 | 6.29 |
| ERA5 Julys 2007–2019, range | 38.2–77.0% | | 40.1–82.8% | 97.7–98.9% | 71.9–88.1% | 2.58–3.04 | 5.59–6.84 |

**The 12-sample check, done properly.** The earlier check found opposing winds in 44% of columns for tuned cBottle
and 66% for ERA5. On every launch-band column of the July window, tuned cBottle has 31.0% [27.4, 34.6] and ERA5
2021 has 68.3% [65.3, 71.0], a gap of −37.3 points [−41.7, −32.9]. Over all latitudes to ±30° the numbers are
17.1% vs 40.5%. The domain matters: the old check used near-equatorial 30° boxes, which is closer to the launch band.

**What it means for steering, July:**

1. *Directions.* Tuned cBottle offers a balloon fewer directions than any July ERA5 year. Its opposing share,
   31%, sits below the lowest ERA5 July (2010, 38%). Its columns hold wind of ≥ 2 m/s in a mean of 3.0 of 8 compass sectors against 4.4 in
   ERA5 2021 (`distributions_jul.png`). North–south reversal is the clearest miss: 75% of columns vs 97.7–98.9% in
   every ERA5 year. The original cBottle is far worse: 8% opposing and 1–2 sectors, because a straight
   interpolation between 50 and 200 hPa traces a straight line in (u, v) and rarely reverses in the band (mean
   1.7 sectors).
2. *QBO phase explains part, not all.* The tuned July window is in an easterly state: mean u over 19.4–20.2 km is
   −14.8 m/s against +6.1 in 2021. Easterly Julys in ERA5 have fewer opposing columns (2010: −23.6 m/s, 38%).
   Against the three ERA5 Julys within 5 m/s of the same upper wind (2015, 2016, 2018), tuned cBottle still falls
   short: 31% vs 46–68% (`stats.json` → `qbo_analogs`). The original window (−21.5 m/s) gives 8% vs 38–46% for 2010
   and 2016.
3. *Shear.* Mean adjacent-level change is about right in size: 2.67 m/s tuned vs 2.88 for 2021 and 2.58–3.04
   across years. The profile is wrong in shape, though. ERA5 peaks at 3.6 m/s near 16.5 km, where u most often
   changes sign (14%). Tuned cBottle is jagged from level to level: 4.16 m/s between the two lowest levels and 2.1–3.6
   above. North–south sign changes stay at about 13% at every height, where ERA5 rises from 9% low down to 18%
   above 17 km (`altitude_jul.png`). The levels are generated one at a time, and adjacent-level noise appears to
   take the place of turning with height.
4. *24-h change (forecast error).* Tuned 5.30 m/s and original 3.66 m/s are below ERA5 2021 (6.37) and below or at
   the bottom of the year-to-year range (5.59–6.84). Training forecasts are therefore easier than the test's. GP is
   far above at 10.4 m/s, so its day-old forecast is much worse than any real one.
5. *Joins.* Neither cBottle source shows a clear jump. Tuned: 1.031 [1.000, 1.062] times the same-hour step
   (per join 1.049, 1.039, 1.006). Original: 1.026 [0.997, 1.059]. ERA5 controls on the same steps: 1.003 and
   0.998. Any excess is at most about 6% of a 3.5 m/s six-hour change, and one window cannot settle it
   (`joins_jul.png`). The export's own RMS check gives join/internal ratios of 1.029 (original) and 1.036 (tuned).
6. *GP and the ERA5 sources.* GP has opposing winds almost everywhere (97.5%) because its fixed mean changes u
   from +12 to −10 m/s with height. Limited ERA5 (2019, westerly) sits inside the ERA5 range, as does the archive.

## Other months and the archive arm (ERA5 and GP only so far, launch band, measured)

| Source | Jan/Apr/Jul opposing | East–west reversal | North–south reversal | 24-h change (m/s) |
|---|---|---|---|---|
| ERA5 2021 (3 windows) | 72.3% [70.3, 74.2] | 80.3% | 96.5% | 6.32 |
| ERA5 limited 2019 (3) | 70.7% [68.5, 73.1] | 77.8% | 97.1% | 6.34 |
| GP random (3) | 96.3% [96.0, 96.5] | 98.4% | 91.7% | 10.09 |
| ERA5 archive (78 windows) | 69.7% [69.3, 70.1] | 77.4% | 97.2% | 6.35 |
| ERA5 2007–2019, yearly range (13 years) | 61.6–77.6% | 66.9–82.4% | 96.8–98.4% | 5.91–6.54 |

All months: the archive arm's 312 windows give 69.9% opposing vs 72.1% for the twelve 2021 windows.

## Files

- `stats.py`: compute (one cache per record) and report (bootstrap, stats.json, figures). `run.sh` runs both.
- `stats.json`: every number above, by band (`launch`, `full`) and month set (`jul`, `jan_apr_jul`,
  `all_months`). It holds per-window values, altitude profiles with intervals and quantiles, distributions,
  differences against 2021, ERA5 per-year values, QBO analogs and joins.
- Figures (png + pdf, `_30deg` = whole record):
  - `columns_*`: column metrics per source with intervals, single windows and the ERA5 yearly range.
  - `altitude_*`: profiles by height.
  - `distributions_*`: largest angle between levels, headings and compass sectors.
  - `joins_*`: 6-h change per step, with joins marked.

## Reproduce

From the repository root (Unicorn alias `unicorn`, Python `~/envs/cbottle/bin/python`, NumPy 2.5, Matplotlib):

```sh
scp paper/generator/stats.py paper/generator/run.sh unicorn:~/gen-stats/
ssh unicorn 'cd ~/gen-stats && mkdir -p logs && sbatch run.sh compute'   # CPU only, dean-compute-02, ~8 min x 8 CPUs
ssh unicorn 'bash -lc "cd ~/gen-stats && bash run.sh report"'           # login node, ~2 min
rsync -a unicorn:gen-stats/out/ paper/generator/
```

`compute` must run on dean-compute-02, because the archive pool is on its local `/scratch`. It skips records
already cached (same size and mtime), so rerunning it after the January and April cBottle exports adds only those
four files. The first full run (job 983137) took 8.4 min on 8 CPUs (1.1 CPU-hours) for 501 records: twelve 2021,
twelve 2019, three GP, all 474 archive windows and, afterwards, the two July cBottle files.

## Caveats

- **One generated window per month.** Each cBottle source has one sample per date, so its QBO state is a single
  draw. The intervals cover sampling within that window, not another draw from the generator. The analog
  comparison is the fairest single-window check available.
- ERA5 is a reconstruction regridded to 1°, not observation. It misses many north–south reversals seen by
  radiosondes (see the main text). The yardstick is "like ERA5", not "like the real atmosphere".
- Clusters of one day × 30° longitude are not independent: tropical stratospheric winds are zonally coherent.
  Intervals are therefore optimistic. The yearly range is the honest scale.
- These statistics do not show that one source trains a better controller. They are independent of the transfer
  results and were computed before any were inspected.
