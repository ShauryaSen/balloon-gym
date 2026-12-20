# Evaluation standards: what the literature does, and what we must disclose

Research notes, 2026-12-19. Web only, no repository inspection. These notes do not redesign the reference
protocol: 48 h raw TWR50, fleet coverage, timed visits, 128 historical 2021 validation launches, 384 launches
from twelve 10-day 2022 windows, and 5 training seeds.

Labels: **[cited]** means read in the primary source at the section given. **[judgment]** means our
recommendation with no direct precedent. "Historical weather" means simulation driven by reanalysis. Only
Bellemare et al. 2020 includes real flight.

## 1. Primary sources and what each one does

| Source | Standard eval set | Train/test split | Cadence | Forecast seen by controller | Uncertainty reported | Cost reported |
|---|---|---|---|---|---|---|
| Bellemare et al. 2020, *Nature* 588:77 ([PDF](https://gwern.net/doc/reinforcement-learning/model-free/2020-bellemare.pdf); [journal](https://link.springer.com/article/10.1038/s41586-020-2939-8)) | 6,000 flights. 5 sites (3 Peru, 2 Kenya) × 100 dates × 12 noise seeds, 2-day trials (Methods, "Simulation benchmark") | Training dates are 2005–2010. Test dates come from 2000–2015 with those years removed. Dates are stratified into five difficulty bins by StationSeeker TWR50 | 3 min | ECMWF forecast blended with in-situ measurements by a Gaussian process. Truth is ERA5 plus procedural noise | 99.9% CI over flights (Fig. 3a). Mann–Whitney U with n = 6,000. Per-flight scatter (Fig. 3c). One trained policy, so no training-seed spread | Power in W alongside TWR50. Training described in days |
| Greaves et al., Balloon Learning Environment ([repo](https://github.com/google/balloon-learning-environment); [blog](https://research.google/blog/the-balloon-learning-environment/); [docs](https://balloon-learning-environment.readthedocs.io/en/latest/getting_started.html)) | Fixed seed suites: `small_eval` (100), `big_eval` (10,000, about 300 GPU-h) | Winds come from a VAE generator. Eval suites are fixed seed lists | 3 min, 960 steps = 48 h | Forecast plus a measure of uncertainty, from forecast and in-situ wind | Not prescribed | Wall-clock note for `big_eval` |
| FOMPC, arXiv [2511.07761](https://arxiv.org/abs/2511.07761) (Sec. V-A, Table II, App. A and C) | BLE seeds [0,1000) for ablations and [0,10000) for the headline result. Same seeds for every agent "to ensure comparability" | **None.** Ablations and the "best configuration" are chosen on the benchmark seeds | Environment steps every 3 min. Replans every 72 min (m = 24) | "Same wind information" as Perciatelli44. Wind-model ablation: forecast, column, GP-column | Mean ± 1.96·sd/√n per controller, not a paired difference | Execution time per step (0.131 s vs 0.0011 s) and power-safety violations |
| Building2Building, arXiv [2607.16534](https://arxiv.org/abs/2607.16534), RLC 2026 ([repo](https://github.com/vtaboga/building2building)) (Sec. 4–6, App. B and F.2) | Fixed test set of 100 buildings per type, plus an 8-building quick subset | 90/10 split stratified by location (climate). Hyperparameters fixed | 5 min | Weather in the observation | 9 training seeds. SE across per-seed medians. Bootstrap SE across buildings for specialists. Medians and min/max/"Beats" counts | Environment steps (1M, 4M), simulation step time, compute source |
| Haroon & Schuler (NRL), arXiv [2510.03823](https://arxiv.org/abs/2510.03823) (multi-HAB coverage) | Comparison against a baseline. Coverage counted as cells visited | No held-out set described. Figures are learning curves over 7,000 training episodes | 1 min, 2,880 steps = 48 h | ERA5 as the "observable forecast". Truth is synthetic winds | Learning curves only | Episodes and timesteps |
| Saunders et al., arXiv [2303.01173](https://arxiv.org/abs/2303.01173) | None. Shows training curves and trained vs untrained agents | Trains on one site, Nov 2022–Jan 2023, "same initial conditions" | 20 min, 3-day episodes | ERA5 every 6 h. Truth is ERA5 plus simplex noise | None | 3 h of training |

General RL evaluation literature [cited]:
- Machado et al. 2018, [1709.06009](https://arxiv.org/abs/1709.06009), Secs. 4–5. Fix a standard protocol, including the sticky-action stochasticity, the termination signal, and reporting at several points in training. Report mean and SD over trials.
- Henderson et al. 2018, [1709.06560](https://arxiv.org/abs/1709.06560). Two groups of 5 seeds from the same algorithm can differ significantly. Report seeds, hyperparameter search and evaluation protocol.
- Agarwal et al. 2021, [2108.13264](https://arxiv.org/abs/2108.13264). With few runs, report interval estimates (stratified bootstrap CIs), robust aggregates such as the IQM, and performance profiles, not point means.
- Colas et al. 2018, [1806.08295](https://arxiv.org/abs/1806.08295). Run a power analysis to choose the number of seeds.
- Patterson et al. 2023, [2304.01315](https://arxiv.org/abs/2304.01315). Empirical design: separate tuning from evaluation and report the tuning budget.
- Cobbe et al. 2020 (Procgen), [1912.01588](https://arxiv.org/abs/1912.01588). Fixed train/test level splits for measuring generalization.
- Jordan et al. 2020, [2006.16958](https://arxiv.org/abs/2006.16958). Performance measures that account for tuning and seed variability.

## 2. Defensible minimum, by item

**Standard vs custom configuration.**
- Precedent [cited]: BLE ships named, fixed seed lists. B2B ships a named test set, a small quick subset, and a normalized-score function. Machado argues one protocol makes numbers comparable.
- Minimum [judgment]: freeze the reference configuration under a name and version, and publish the launch lists and the scorer. Any change, whether horizon, cadence, forecast product, radius, or launch list, makes a *custom* configuration. A custom configuration gets its own label, and its numbers are never placed in the same column as the standard numbers.
- Trap [cited, FOMPC App. C]: 10k-seed means ran consistently higher than 100–1,000-seed means. Seed-set size and composition shift the level, so subsets are not interchangeable with the full set.

**Changing information (forecast, noise, generator, truth swaps).**
- Precedent [cited, FOMPC App. A]: changing the wind field "changes the nature of a trial … a set of seeds is no longer comparable" across noise levels. They therefore report ΔTWR against a reference controller within each condition.
- Minimum [judgment]: across conditions, report paired deltas against a fixed reference controller run inside the same condition. Raw cross-condition TWR shifts mix controller change with problem difficulty.

**Forecast access.**
- Precedent [cited]:
  - Bellemare: Gaussian-process blend of forecast and measurements.
  - BLE: forecast plus uncertainty.
  - FOMPC: same information as the RL baseline, but with an online forecast-error model. Its ablation shows that estimating forecast error matters more than the forecast alone.
  - Haroon & Schuler, Saunders: ERA5 as the forecast, with truth built from noise or synthetic winds.
- Minimum disclosure [judgment]:
  - forecast product
  - issue time, lead time and refresh cadence
  - spatial and vertical resolution
  - whether the forecast is a separate product or derived from truth by adding noise
  - whether in-situ wind is observed
  - that every controller, including baselines and MPC, sees the same information, or how it differs
- Trap: "forecast = truth + synthetic noise" (Bellemare, Saunders, BLE) and "forecast = ERA5, truth = synthetic" (Haroon & Schuler) set the forecast-error statistics by construction. They are not real forecast skill.

**Action cadence.**
- Precedent [cited]: 3 min (Bellemare, BLE), 1 min (Haroon & Schuler), 20 min (Saunders), 5 min (B2B). FOMPC steps every 3 min but replans every 72 min, and its replan ablation spans 36–576 min.
- Minimum [judgment]: report simulator step, decision interval and replan interval separately, for every controller.

**Seed and launch pairing.**
- Precedent [cited]: Bellemare and FOMPC run every controller on identical flight configurations. Both then use *unpaired* statistics: Mann–Whitney in Bellemare, per-controller CIs in FOMPC.
- Minimum [judgment]: use the same launch list for every arm and report paired per-launch differences with CIs. Paired analysis is tighter and is the honest use of paired data.

**Uncertainty: two sources, which must not be merged.**
- Precedent [cited]: Bellemare and FOMPC have one policy each, so their CIs cover launches only. B2B gives 9 training seeds with SE across per-seed medians. Henderson and Agarwal show that seed variance dominates with few runs.
- Minimum [judgment, consistent with the user's rule]: report the mean and spread across the 5 training seeds. Report launch-level CIs computed within each seed or with a hierarchical bootstrap (seed, then launch). Do not quote a launch-only CI as if it covered training variance.
- With n = 5, frame between-arm claims as interval estimates (Agarwal), not significance tests.

**Training, validation and test splits.**
- Precedent [cited]:
  - Bellemare: test dates exclude training years, and dates are stratified by difficulty.
  - B2B: location-stratified 90/10 split with fixed hyperparameters.
  - Negative examples: FOMPC tuned on its own evaluation seeds; Saunders had no held-out set; Haroon & Schuler reported training curves.
- Minimum [judgment]: all selection, including hyperparameters, checkpoints and controller variants, uses training or 2021 validation data only. 2022 is reported once per frozen configuration. Record in the ledger what was looked at in 2022, and when.

**Reports and cost.**
- Precedent [cited]: FOMPC gives per-step compute and safety violations. Bellemare gives power. B2B gives environment steps, simulation step time and compute source.
- Minimum [judgment]:
  - training environment steps and wall-clock per seed
  - hardware
  - per-decision inference time, important when comparing against MPC or planners
  - evaluation cost
  - resource or safety metrics (power, ballast, early terminations) next to TWR50, coverage and visit metrics

## 3. Interpretive traps in our reference protocol, with required disclosures

1. **Clustered 2022 launches.** 384 launches fall in 12 ten-day windows, 32 per window. Launches within a window share weather regimes, so the effective sample size lies between 12 and 384.
   - Disclose this.
   - Bootstrap by window (cluster) for 2022 CIs.
   - Show per-window results. *[judgment; Bellemare's 12 noise seeds per date are the same structure, and the paper does not address it]*
2. **Window selection rule.** Bellemare stratified dates by baseline difficulty, which ties the benchmark to StationSeeker. State how the twelve windows and the 2021 launches were chosen (calendar rule, random draw, or otherwise) and the seasonal coverage.
3. **Raw TWR50 denominator.**
   - State that it is over the full 48 h.
   - State how early termination, out-of-domain exits and burst are counted. FOMPC had to handle MPPI terminating early in 92 seeds.
   - State the initial-distance distribution, because launch offset from the station strongly drives 48 h TWR.
   - Never mix TWR50 with reward, or with normalized scores such as the B2B reactive-normalized score or the Reincarnating RL teacher-normalized score.
4. **Cross-paper numbers.** BLE, Perciatelli44 and FOMPC figures (≈32%, ≈39% TWR50) come from tropical VAE winds, seeds over 2011–2014 at −10° to 10° latitude, and different seed counts. Bellemare's 55.1% comes from a 6,000-flight ERA5-noise benchmark at Peru and Kenya sites. None of these is on our launches. Cite them as context only, never as a "beats the state of the art" comparison.
5. **Historical weather vs real flight.** All our results are simulation on historical reanalysis. Only Bellemare (39-day Pacific test, Fig. 4) has flight evidence, and even there the commentary notes favourable equatorial conditions.
6. **Coverage and timed visits have almost no precedent.** The only balloon coverage paper (Haroon & Schuler) defines coverage as mean group TWR and a visited-cell heatmap, and reports training curves only. Our metric definitions are therefore [judgment]: give exact formulas, aggregation (per launch, then across launches), and the treatment of overlap and ties.
7. **Selection leakage.** FOMPC's "best configuration" was picked on the evaluation seeds. State explicitly that no setting was selected on 2022, and list any 2022 views taken before configurations were frozen.
8. **Unequal compute and information.** Disclose the planner horizon, replan interval and inference time per controller. FOMPC's gain over Perciatelli44 comes with about 120× per-step compute.
