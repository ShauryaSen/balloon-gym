# Plan: generator quality, speed, and the paper's generator section (2026-12-13)

Scope: evaluate the fine-tuned cBottle-video (45 + 36 band channels, levels 49-66 = 52.9-133.9 hPa) against held-out
ERA5 2021-2022; measure speed fairly; produce the generator section's figures and tables. Plan only: nothing
implemented, committed or launched. The fine-tune fix (frozen cBottle + side UNet) belongs to another worker; this
plan only consumes its checkpoint.

Labels: **cited** (link), **measured** (our runs; file named), **inferred** (our reasoning, not yet tested).

## 0. Decisions for Shaurya (recommendation first)

| # | Decision | Recommendation | Why / alternative |
|---|---|---|---|
| Q1 | CRPS / energy score for an *unconditional* generator | **Climatological ES/CRPS:** 25 dates x 4 members (100 blocks, ~1.5 GPU-h), scored against ERA5 truth and compared with an ERA5-analog ensemble (same calendar date, 4 random years of 2007-2019) | One unconditional sample per date has no skill to score, so a proper score only means something against an equally uninformed reference (inferred). Alternative: a conditional forecast ensemble (`keep_frames=[0]`, 20 dates x 8 members, ~2.5 GPU-h) scored against persistence. Only worth it if the new fine-tune trains frame revealing (D7) and the paper uses the generator as a forecast. |
| Q2 | Score BLE's VAE wind model on the same metrics | **Yes.** It is the paper's natural comparison, and it costs CPU only. | Its domain differs: a 21x21 grid over ±500 km, 10 pressures 50-140 hPa, 9 frames over 48 h (measured, `balloon-learning-environment/.../generative/vae.py` `FieldShape`). So both ours and ERA5 must be cut to that box and those pressures first. |
| Q3 | Fewer sampler steps for speed | Use them only if spectra, W1 and opp-wind stay within the ERA5 floor on 20 blocks; otherwise keep 18 | Speed must not change results (checklist). |
| Q4 | Port to earth2studio `CBottleVideo` / PhysicsNeMo | **No port; cite it.** | earth2studio's `CBottleVideo` uses the same 18-step Heun EDM sampler by default ([docs](https://nvidia.github.io/earth2studio/main/modules/generated/models/px/CBottleVideo/)). So the wrapper itself gives no speedup (inferred). We found no distilled or few-step cBottle. NVIDIA's FastGen distilled CorrDiff from 18 steps to 1 at 23x ([NVIDIA blog, 2026-01-27](https://developer.nvidia.com/blog/accelerating-diffusion-models-with-an-open-plug-and-play-offering)). That belongs in future work, not before Dec 17. |
| Q5 | Eval size | 100 held-out dates, the same `linspace` picks as `/scratch/sps252/cbottle_eval` (reuse its `era5.npy` and `original.npy`; regenerate only `finetuned.npy`) | Floors depend strongly on n. At n = 12 the ERA5-halves W1 u was 2.10 m/s; at n = 100 it was 0.68 (measured, `runs/cbottle_ft2_eval12/eval.md` vs `runs/cbottle_eval/eval.md`). Twelve blocks cannot support paper claims. |
| Q6 | GPU access | Ask Sarah or the other worker for one GPU for ~3 h on Dec 14 and ~3 h on Dec 15-16. Otherwise run on another Unicorn partition if we have access (sinfo shows Ada, A6000, H200 nodes; access not checked). | dean-compute-02 has 4 x RTX 6000 Ada, which the fine-tune fix uses. |

## 1. Quality checks

### 1a. Bootstrap CI bug in `stratodiff/tools/cbottle_eval_metrics.py` (found in the code)

`zonal_error()` (A1) draws **independent** indices for prediction and reference:
`err(z_pred[RNG.integers(0, n, n)], z_ref[RNG.integers(0, n, n)])`. The blocks are **paired by date**: same dates,
same SST and calendar conditioning. Independent resampling gives each side a different seasonal mix. Two symptoms
follow:
- **The interval does not contain its own estimate.** Examples: tas 0.867 [0.885, 5.88], U50 floor 1.65
  [2.16, 10.9] (measured, `runs/cbottle_ft2_eval12/eval.md`). The point estimate falls below the lower bound
  because resampling noise adds positive variance to an RMSE.
- **Upper bounds are 3-7x the estimate**, because season mismatch dominates. That makes the interval useless.

The second bug affects every metric: **the noise floor uses half the sample.** "ERA5 halves" compares n/2 blocks with
n/2 blocks, but the model compares n with n. A noise-driven RMSE or W1 scales roughly as 1/√n, so the floor and the
model are not on the same footing (inferred). The floor's dates are also unpaired (even vs odd), while the model's
are paired.

Fix (new helper `paired_bootstrap(stat, pred, ref, boots=1000, seed)` in `cbottle_eval_metrics.py`):
1. Resample **one** index vector of dates and apply it to pred and ref alike.
2. **Score model and floor on the same footing:** the model on the h1 dates against ERA5 on the h2 dates, and ERA5
   h1 against ERA5 h2. Both comparisons then have equal n and the same date offsets. Report the difference
   (model − floor) with its paired-bootstrap 95% interval. "Within the floor" then means the interval contains 0.
3. Use basic (pivot) intervals `2·est − q` for biased statistics such as RMSE and W1, or bootstrap the squared error
   and take the square root. Assert in the code that the estimate lies inside its own CI.
4. Use a local `np.random.default_rng(seed)` per metric, not the module-global `RNG`, so results don't depend on
   call order.
5. Apply the same helper to A2, A3, B1 and all new metrics; they currently have no CI at all.

Also wrong or missing in the current output:
- `SR_E` is windeval's **log-PSD RMSE of kinetic energy**, not an energy score (cited in code:
  `balloon-env-dev/src/eval/windeval/metrics/suite.py` `METRIC_INFO`). Name it "KE spectral residual" in the paper.
  The real energy score is added in 1b.
- `run_suite` is called without `dz`, so **shear W1 is silently NaN**. Pass a Δz for levels 49-66 (hypsometric from
  `full_level_pressure` at T ≈ 217 K, assumed; or ERA5 Z climatology if we have it).

### 1b. Metric set (what a reviewer expects for a wind generator used for steering)

| Metric | Exists? | Where / what to add | Data |
|---|---|---|---|
| Zonal KE spectrum, band levels 49 / 57 / 66, tropics (±20°) and 30-60° | Only U50 (cBottle channel), 3 band ratios | Extend `zonal_spectrum` to band u, v: KE = ½(\|û\|²+\|v̂\|²). Plot full curves with a bootstrap band. Keep windeval SR_E for the boxes. | 100 blocks |
| Marginals per level (u, v, speed): W1, mean bias, std ratio, 1%/99% quantiles | Level-averaged W1 only (windeval) | `per_level_marginals(u, v)` → 18-row table; Q-Q at 3 levels | same |
| Vertical shear ∂u/∂z, ∂v/∂z distribution | Present in windeval but NaN (no dz) | Pass dz; also W1 of Δ-direction between level pairs vs separation | same |
| Direction diversity (what the balloon steers with) | opp-wind frac (≥90°, both ≥5 m/s) | Add **"origin in convex hull" fraction**: share of columns whose 18 wind vectors surround zero, so the balloon could hold station in principle (inferred to be the most control-relevant single number). Add **circular range** of level directions. Report by latitude band with floor. | same |
| Temporal autocorrelation, lag 6-66 h | SR_time + dispersion (windeval, boxes) | `lag_autocorr(u)`: per-pixel anomaly autocorrelation at lags 1-11 frames, levels 49/57/66, tropics and midlatitudes | same |
| CRPS / energy score | none | `energy_score(ens, truth)` on 3 levels x box columns; CRPS per level; climatological version per Q1 | 100 extra blocks (4 per date) |
| Tropical row / QBO | B2: regime fractions at 3 levels, W1 vs 2007-2019 | Add the **full tropical-mean u profile** per block (18 levels) as a 2-D histogram vs ERA5 2007-2019. With n = 100, regime shares have ±~0.09 binomial 95% CI (inferred); report it. | same + band files |
| Cross-channel consistency | B3 (level 49 vs own U50: 0.69 vs ERA5 0.994, measured at n = 12) | Keep; add the level-66 vs U200 analogue | same |
| cBottle's own channels not degraded | A1-A4 | Keep, with the fixed CI. The side-UNet design should make these identical to the original (inferred); state it as a check. | same |
| Baselines in the table | ERA5 floor only | **Linear regression from the 45 channels** (stage-A model; "interpolate, don't generate"), **BLE VAE** (Q2), **climatology** (frozen mean) | CPU |

New code goes into `cbottle_eval_metrics.py` as a section `C. steering metrics`, plus `tools/ble_vae_baseline.py`
(decode N latents, regrid ours and ERA5 to BLE's box and pressures, run the same functions). The metrics script
already loads everything; it is CPU-bound and takes ~1 h at n = 100 (inferred).

### 1c. Regression figure (how much do cBottle's levels predict the band)

Measured (stated in the brief; the script was not found in `stratodiff/tools`, so locate it on Unicorn or rewrite it
as `tools/band_regression.py`): per-pixel linear regression from the 45 channels gives mean R² 0.87 (u) and 0.68
(v), residual 1-6 m/s, and residual correlation 0.94 between adjacent levels. Fit on 2007-2019 and score on
2021-2022; confirm the existing result did the same.

**Figure G6 (3 panels; 4 if time allows):**
- (a) R² vs pressure, u and v, with pixel-wise 10-90% spread.
- (b) Residual RMS (m/s) vs pressure. Reference lines: ERA5's own wind error near 50-70 hPa, 3.2-3.8 m/s
  ([EGU26-14427](https://meetingorganizer.copernicus.org/EGU26/EGU26-14427.html)), and gravity-wave amplitude
  2-4 m/s ([ACP 2014](https://acp.copernicus.org/articles/14/6785/2014/acp-14-6785-2014.pdf)).
- (c) The 18x18 residual correlation matrix.
- (d) **R² of level-to-level differences** (u_{k+1}−u_k, and of the direction difference). This is the key panel:
  steering depends on differences between levels, and a 0.94 adjacent-residual correlation means much of the residual
  cancels in differences. Panel (d) says whether regression already gets shear right or misses it (unknown).

Map inset of R² by latitude, optional. CPU only, about 3 h with 2 years of 6-hourly data, subsampled.

## 2. Speed

Current cost (inferred from Slurm elapsed time, not timed per block): job 802381 (100 dates x original + fine-tune,
plus metrics) took 3:04:46, and job 841102 (12 dates, same) took 0:24:30, both on 1 RTX 6000 Ada. The difference
gives **~1.8 min per date-pair, so ~55 s per 12-frame block** at 18 Heun steps (35 network evaluations), bf16
autocast, batch 1, including ERA5 load. The side UNet adds some cost; measure it.

**Day-1 benchmark (`tools/cbottle_speed.py`, ~1.5 GPU-h on one GPU):**
1. Per block: warm-up, then median of 5 with `torch.cuda.synchronize()`. Grid: steps {18, 12, 8, 6} x batch
   {1, 2, 4} (48 GB permitting) x `torch.compile` on/off. Report s/block and peak memory.
2. Quality at reduced steps: 20 dates per step count, run through spectra, W1 and opp-wind (Q3). About 1 GPU-h.
3. **BLE VAE** (`balloon_learning_environment/env/generative_wind_field.py`, `GenerativeWindField.reset_forecast`):
   jit-compiled `decoder.apply` for 1 and 64 latents, on CPU and GPU. Laptop CPU first: no cluster needed.
4. **ERA5 I/O.** (a) Read one 12-frame band block from `/scratch/sps252/era5_cbottle/*.band.npy`: cold and warm
   cache. (b) Fetch the same block from ARCO over the network: 18 levels, u and v, 12 frames. For scale, the earlier
   measurement was 7.5 s per hour of all-level coefficients (measured, `stratodiff/ROADMAP.md`). (c) Load a
   balloon-sim `.npz` record per episode.

**Fair comparison (table G2).** Generation is offline: generated weeks are exported as records that the env reads
exactly like ERA5. So env step cost is identical, and the comparison is **one-time dataset cost**. Report two
columns:
- **Wind values per second:** lon x lat x level x time x 2 per wall-second, hardware named.
- **Seconds per episode-equivalent of wind:** a 1000 km x 1000 km x 48 h x 10-level box, BLE's unit.
  - Ours makes ~500 such boxes of area per global block (Earth 5.1e8 km² / 1e6 km², inferred). Only part of that is
    usable; state which latitudes.
  - BLE makes one box per decode.
  - ERA5 is capped by the archive (2007-2022) and by I/O.

State the remaining differences explicitly: resolution (~1° vs ~50 km), fidelity (table G1), and that BLE's
"truth" adds Simplex noise. Expect BLE to win raw speed by orders of magnitude (inferred). Our argument is
fidelity at affordable cost, plus unlimited samples beyond the 16 ERA5 years.

## 3. Paper figures and tables (generator section)

| ID | Content | Source |
|---|---|---|
| G1 | Maps: ERA5 vs generated at level 57 (~84 hPa), u and speed, same date and SST; inset: one column's 18-level hodograph | `cbottle_eval_viz.py` (extend) |
| G2 | KE spectra, levels 49 / 57 / 66, tropics and midlatitudes; ERA5 with floor band; original cBottle at 50 hPa for reference | 1b |
| G3 | Vertical structure: (a) mean and std profiles of u, v vs pressure; (b) shear W1 per level; (c) direction diversity (opp-wind, convex-hull fraction) by latitude, with floor and BLE VAE | 1b, Q2 |
| G4 | Tropics / QBO: tropical-mean u profile histograms, generated vs ERA5 2007-2019 vs 2021-22; regime shares with CI | B2 extended |
| G5 | Autocorrelation vs lag (6-66 h), 3 levels | 1b |
| G6 | Regression predictability (appendix, or as motivation for generating rather than interpolating) | 1c |
| T1 | Summary: rows = metrics; columns = fine-tune, original cBottle (shared 200/50/10 hPa only), regression, BLE VAE, climatology, ERA5 floor; model − floor with 95% paired CI | all |
| T2 | Speed and cost | 2 |

All plots come from `eval.json` through one script, `tools/cbottle_paper_figs.py`, so swapping the checkpoint is a
single command.

## 4. Schedule and compute

| Day | Work | GPU-h (1 x RTX 6000 Ada) |
|---|---|---|
| Sat Dec 13 | Bootstrap/floor fix + C-section metrics, developed on the existing 100-block `/scratch/sps252/cbottle_eval` (old fine-tune; tests the pipeline). BLE VAE timing on laptop. Find or write regression script. | 0 |
| Sun Dec 14 | Speed benchmark + step-count quality (2.1-2.2, 2.4). Regression fig G6. BLE VAE baseline regridding. | ~2.5 |
| Mon Dec 15 | When the fixed checkpoint lands: 100 dates `finetuned.npy` (~1.5-2 GPU-h) + 100 blocks for ES/CRPS (Q1, ~1.5) → metrics (CPU ~1 h). | ~3.5 |
| Tue Dec 16 | Figures G1-G5, tables T1-T2; first prose. | 0 |
| Wed Dec 17 | Draft section in; rerun on a later checkpoint only if one appears (~2). | 0-2 |

Total ~6-8 GPU-h (inferred from the ~55 s/block estimate). Read `done.npy` to resume; the sampler already resumes per
date.

Commands (Slurm, after the code exists; patterned on `~/stratodiff/runs/cbottle_ft2_eval12.sh`):
```
ssh unicorn 'bash -lc "sbatch ~/stratodiff/runs/cbottle_speed.sh"'          # partition dean, 1 GPU, --time=180
ssh unicorn 'bash -lc "sbatch ~/stratodiff/runs/cbottle_eval_final.sh"'     # sample --n 100 (finetuned only) + metrics
```
`cbottle_eval_sample.py` needs a `--only finetuned` flag (and `--members 4` for Q1) so that the existing
`era5.npy` and `original.npy` are reused. Check first that `stats.npz` of the new run matches the one used to
normalise `era5.npy`'s band. If it does not, re-dump ERA5 (CPU, minutes).

## 5. Risks

- **The fixed checkpoint is late or still fails** (grain, or band stuck at σ²). Build everything on the old
  checkpoint now. If the fix fails, T1 reports the regression baseline (stage A) as the band generator, which
  1c already supports.
- **GPU contention** with the fine-tune on dean-compute-02 (Q6).
- **QBO:** with no QBO input (D5), the n = 12 run made neither regime at level 49 (0 of 12, measured). If that holds
  at n = 100, it is a reported limitation, not something to fix by Dec 17.
- **Fairness of BLE comparison:** the domain, levels and resolution differ. Regrid both to BLE's box, and say so in
  the caption.
- **Multiple comparisons:** ~20 metrics x 3 levels. Make claims only from T1's paired intervals, and present per-level
  detail as descriptive.
- **windeval `MIN_FRAMES` override (16 → 12)** applies to both sides. Mention it in the appendix.
