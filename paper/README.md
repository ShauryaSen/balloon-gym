# Paper and evidence

This folder holds the paper source and the data behind its results. From the repository root:

```sh
python paper/tables.py       # print every number in Tables 3-8 and the results quoted in the text
make -C paper figures        # redraw the figures
make -C paper                # build main.pdf (needs latexmk)
```

`tables.py` and the figure scripts need only NumPy and Matplotlib, except Table 3, which reads the package's
reference configurations. They read the files below and fly nothing.

Tables 6-8, the throughput figure and the controller and training details are in `appendix.tex`, which `main.tex` does not currently
include. The numbering here is the one it gives when included.

| Paper item | Data | Script | Command |
|---|---|---|---|
| Table 3, reference missions | `balloongym.config` | `tables.py` | `python paper/tables.py` |
| Table 4, throughput; training times | `benchmark/speed.json`, `physics.json`, `powered_training.json` | `tables.py` | `python paper/tables.py` |
| Table 5, baseline scores | `scores/station_keeping.csv`, `area_coverage.csv`, `targeted_observation.csv` | `tables.py` | `python paper/tables.py` |
| Table 6, training resolution, and its intervals | `scores/training_levels.csv` | `tables.py` | `python paper/tables.py` |
| Table 7, training winds, and the four-year differences | `scores/training_sources.csv`, `training_days.csv`, `training_exits.csv` | `tables.py` | `python paper/tables.py` |
| Table 8, forecast error | `scores/forecast_error.csv`, `forecast_error/error_fields.json`, `loon/day_old_era5.json` | `tables.py` | `python paper/tables.py` |
| Comparison of the powered balloon with BLE | `benchmark/physics.json`, described in [physics.md](benchmark/physics.md) | `tables.py` | `python paper/tables.py` |
| Fidelity-transfer figure and the July 2021 results in the text | `scores/july_fidelity.csv` | `figures/fidelity-transfer.py`, `tables.py` | `python paper/figures/fidelity-transfer.py` |
| Training-winds figure | `scores/training_days.csv`, `training_sources.csv`, `station_keeping.csv` | `figures/training-winds.py` | `python paper/figures/training-winds.py` |
| Throughput figure | `benchmark/speed.json` | `figures/throughput.py` | `python paper/figures/throughput.py` |
| Checkpoint selection | `scores/validation_curves.csv`, `training_runs.csv` | | |
| Choice of the station-keeping PPO settings | `scores/ppo_tuning.csv` | | |
| Launch lists | [weather/](weather/README.md) | | |

`tests/test_report_evidence.py` checks the reported values against these files.

## Data

Each score file has one row per flight. `launch` is the launch seed and `month` the month of its weather record. `seed` is
the training run, empty for controllers that are not trained. Scores are fractions, so station-keeping hours are 48 times
the score. Rows with the same launch flew the same weather from the same start, so controllers can be compared launch by
launch.

- `fompc_true_wind` in `station_keeping.csv` is FOMPC planning on the wind that moves the balloon.
- `training_forecast` in `forecast_error.csv` is `day_old` for the reference QR-DQN policies and `matched` for policies
  trained at the forecast error they are flown with (two runs at 1.0 and 3.2 m/s, three at 5.0 m/s).
- `july_fidelity.csv` has no `month` column, because every flight starts at 00 UTC on 16 July 2021. `varied` is the
  property that was simplified (`levels`, `hours` between snapshots or `degrees` between grid points) and `setting` its
  value. `none` is the original record. `mpc_measurements` is MPC with onboard measurements.
- `training_days.csv` and `training_sources.csv` cover the test years 2020, 2022, 2023 and 2024 (`year`), with the same
  launch seeds in each. The five 30-day runs are the reference QR-DQN policies, so their 2022 scores also appear in
  `station_keeping.csv`.
- `training_exits.csv` counts each run's training episodes and those that ended at the edge of the sampled region.
- `validation_curves.csv` holds every validation score during training. `step` counts steps of 128 parallel balloons for
  station keeping and PPO iterations for the fleet missions. `training_runs.csv` gives the checkpoint each run kept and
  its wall time.
- `ppo_tuning.csv` holds 12 candidate settings with two training seeds each. `last_quarter_hours` is the mean
  validation score over the last quarter of training. Candidate 6 has the highest average over its two seeds and was used.

## What was run

**Reference baselines.** Every controller flew the 384 launches of 2022, 32 in each month. QR-DQN and station-keeping PPO
trained on three ERA5 records from January, April and July 2019, with training seeds 1-5, 128 parallel balloons and
40 million transitions. QR-DQN used two hidden layers of 256 units, 51 quantiles, a learning rate of 5e-5, a discount of
0.993 and five-step returns. PPO held each command for ten steps and used a learning rate of 1e-3 and an entropy
coefficient of 0.03. Fleet PPO trained one policy per mission on 312 ERA5 records from 2007-2019, with training seeds 1-5
and 2,000 iterations of 64 fleet episodes. Each run kept the checkpoint with the best mean score on the 128 launches of
2021. FOMPC and greedy steering ran with the package defaults. The published policies are these checkpoints.

**July 2021 fidelity study.** QR-DQN trained in the original July 2021 ERA5 record (hourly, 18 levels, 2-degree grid) and
in 14 simplified copies, five runs each. MPC planned 12 hours ahead on each copy, with and without onboard measurements.
Every flight was scored in the original winds from the same 32 launch sites.

**Training resolution.** The fifteen QR-DQN policies trained with 2, 6 and 18 levels in the July 2021 study flew the 384
launches of 2022 in 18-level wind. Intervals use 20,000 bootstrap draws of months, launches within months and training
runs.

**Training winds.** For the amount of historical weather, QR-DQN trained on 3, 24, 72, 144 or 312 ten-day ERA5 records with
41,728 launches in every case. For the source of the winds, it trained on 324 samples covering 48 hours and 500 km either
side of the station from each of ERA5, BLE's generator, a Gaussian process fitted to ERA5, and cBottle as released and as adapted,
with the same forecast errors in every source. All runs used 40 million transitions, five training seeds and the 2021
launches for checkpoint selection. Intervals use 10,000 bootstrap draws of weather records, launches within records and
training runs.

The adapted cBottle model is not public yet. Its scores are here, but its winds cannot be regenerated from this
repository.

**Forecast error.** One Gaussian-process error field was drawn per weather record and scaled to 1.0, 3.2, 5.0 and 5.7 m/s,
so the settings differ only in size. The forecast is the true wind minus that field. FOMPC and the five reference QR-DQN
policies flew the 128 launches of 2021 at each setting, always correcting the forecast with an assumed error of 3.2 m/s.
`error_fields.json` records the kernel, the random key and the measured size of each field.

**Loon winds.** ERA5 from 24 hours earlier was compared with wind inferred from 769 Loon flights between 2014 and 2019,
at 3.6 million positions. `loon/day_old_era5.json` holds the errors with 95% bootstrap intervals over flights.

**Speed.** Throughput was measured with random actions on one core of an Intel Xeon Gold 6448Y and on one NVIDIA RTX 6000
Ada GPU, taking the median over repeated 48-hour episodes. BLE is commit `72082fe` with its source unmodified and its
default generated wind; BalloonGym flew one ERA5 record. The powered balloon was timed in a separate job, which also timed
the kinematic balloon. `speed.json` gives training times over 15 kinematic runs as a median and range, not run by run.
The ten runs in `powered_training.json` used several GPU types.

The scripts that ran these experiments are in [run_scripts](run_scripts/README.md) and the repository's `scripts` folder.
File paths and machine names in the data were normalised: run folders start with `runs/` and machines are `gpu-node` or
`cpu-node`. No measured value was changed.

## Sources

Contains modified Copernicus Climate Change Service information (ERA5; Hersbach et al., 2020,
<https://doi.org/10.1002/qj.3803>). Neither the European Commission nor ECMWF is responsible for any use of this
information. Loon data: Rhodes and Candido (2021), *Loon Stratospheric Sensor Data*,
<https://doi.org/10.5281/zenodo.5119968>, CC BY 4.0.
