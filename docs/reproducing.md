# Reproducing the Paper

## Benchmark Splits and Automatic Download

`balloongym.splits` defines two frozen evaluation splits built from 18-level, 1-degree, 6-hourly tropical ERA5 windows
(`30S` to `30N`, all longitudes, 240 h starting 00 UTC on the 16th of each month):

| Split | Windows | Launches | Use |
|---|---|---|---|
| `valid2021` | 12 windows of 2021 (`era5_val/`) | 128 (`200,000..200,127`) | Model and checkpoint selection |
| `test2022` | 12 windows of 2022 (`era5_test_coarse/`) | 384 (`0..383`, 32/month) | Final reporting (run once) |

The 24 split records are hosted publicly on Hugging Face ([ssen-dev/balloongym-era5](https://huggingface.co/datasets/ssen-dev/balloongym-era5), pinned revision). On the first
call to `bg.evaluate_split(...)`, missing files are downloaded into `$BALLOONGYM_RECORDS/<split_folder>` (default
`~/.cache/balloongym`) and verified against `splits.RECORD_SHA256`.

```python
import balloongym as bg

policy = bg.pretrained("station_keeping", "ppo", seed=1)
# On a connected machine this downloads test2022 (~740 MB) on first use:
# res = bg.evaluate_split("station_keeping", "ppo", "test2022", params=policy)
print("loaded pretrained station_keeping ppo:", len(policy["actor"]), "actor layers")
```

## Baseline Table and Study Scripts

- **Reproduce Table 5 (baseline scores on `test2022`):**

  ```bash
  python scripts/reproduce_table.py
  python scripts/reproduce_table.py --include-fompc   # adds FOMPC (slower on CPU)
  ```

- **Evaluate a single controller or checkpoint:**

  ```bash
  python scripts/evaluate.py area_coverage greedy_steering
  python scripts/evaluate.py station_keeping qrdqn --params path/to/params_best.npz --split valid2021
  ```

- **Re-implementations of the forecast-error and wind-resolution studies (tables in `paper/appendix.tex`):**

  ```bash
  python scripts/study_forecast_error.py --controller both
  python scripts/study_resolution.py --levels 2 6 18 --steps 312500
  ```

- **Paper tables and figures (from stored CSV/JSON evidence in `paper/`):**

  ```bash
  python paper/tables.py
  make -C paper figures
  make -C paper
  ```

Note: the adapted cBottle checkpoint used in Section 6.2 is not public yet and is not bundled with this package.
