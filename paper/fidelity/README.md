# Complete fidelity results appendix

Reproducible CSV tables and publication-ready booktabs LaTeX appendix covering all 73 planner (MPC) conditions and all 36 learner (QR-DQN) conditions from the November 2026 fidelity sweeps.

## Artifacts

- [`build.py`](build.py) — offline verification and build script (requires Python 3.9+ and NumPy; reads `paper/evidence/twr50.csv`, `paper/evidence/flights.csv`, `results/qrdqn/sweep/*/test.json`, and `results/qrdqn/r2-C*/test.json`).
- [`planner.csv`](planner.csv) — all 73 MPC/coast conditions across four 2021 dates (`2021-04-16`, `2021-07-16`, `2021-09-16`, `2021-10-16`), 32 paired launch seeds (`0..31`) per date (`9,344` unique flights), raw TWR50 (%), hours within 50 km, paired differences vs. `truth`, and paired `on - off` readings gains with 95% bootstrap intervals over the 32 launch seeds.
- [`learner.csv`](learner.csv) — all 36 QR-DQN conditions (`truth` from `r2-C1..5` plus 35 `sweep/` conditions) on `2021-07-16`, 5 training seeds (`1..5`) × 32 test launches (`5,760` test flights), per-seed TWR50 (%), 5-seed mean, sample SD, min–max range, hours, best-validation TWR50 (%) inside the training simulator, paired differences vs. 18-level `truth` (`r2-C1..5`) with 95% bootstrap intervals over 32 launches × 5 seeds, and July MPC (readings-on) reference comparison.
- [`appendix.tex`](appendix.tex) — compact booktabs LaTeX appendix designed for `\input{fidelity/appendix.tex}` from `paper/main.tex` using `rlj.sty` and `booktabs` with no extra packages.

## Reproduction

Run from the repository root:

```sh
python paper/fidelity/build.py
```

## Protocol notes

1. **Planner vs. learner manipulation:** In the planner sweep, the balloon always flies in true 18-level ERA5 winds and only the 12 h MPC prior/belief changes (`readings off` vs. `on/` with copy-specific 8-week error kernels). In the learner sweep, every policy flies at test time in true 18-level July wind with the real day-old forecast and onboard readings (`MEASURED_KERNEL`, $\sigma = 5.01\text{ m/s}$); only the training and validation simulator wind (`sim_truth`) changes while the real July forecast error (`truth - forecast`) subtracted from `sim_truth` stays fixed (`scripts/train_qrdqn.py`).
2. **Separate December reruns:** Do not mix these November 2026 scores with `paper/pilot/flights.csv` (Dec 11) or `paper/transfer/steps.csv` (Dec 13), which used BalloonGym commit `3fa87ae`, staggered start hours (`25..174`) in August–October, and strict `< 50 km` arrival counting.
3. **Missing / excluded items:** `2021-08-16` is omitted from `twr50.csv`/`flights.csv` (used in fitting the 8-week error covariance kernels); July-only MPC ablation arms (`climb=2`, `horizon=6/24h`, `base` error shapes, 3 h `greedy`, `reach`, `gap`) are excluded from `twr50.csv`; 33 of 36 QR-DQN conditions lack non-July evaluations; QR-DQN lacks `coast`, readings-off, and perfect-wind oracle runs; `sweep/persistence-s1..5` exists in `sweep/` though skipped by `scripts/score_fidelity_on.py`; and `r2-A1..5` (not selected on validation) is separate from setup C (`r2-C1..5`).
