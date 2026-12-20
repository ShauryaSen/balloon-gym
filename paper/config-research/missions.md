# Mission settings in prior balloon studies: evidence notes

Scope: literature only (web, 2026-12-19). Our three fixed 48 h references are not reopened here:
station keeping (raw fraction of time within 50 km), four-balloon area coverage (500 km-radius disk,
100 km footprints, overlap counted once), targeted observation (8 sites, within 50 km, 6 h opening every 12 h).
Point-to-point is out of scope.

Labels: **cited** = read in the primary text at the location given; **assumed** = our inference.

Terms used below:
- **Proxy reward**: what the agent is trained on.
- **Mission score**: what is reported.
- **Normalization**: any rescaling of the score.
- **Comparability**: whether numbers from different papers can be compared.

## Sources read

| # | Source | Task / horizon | Proxy reward | Mission score | Varied | Fixed / assumed |
|---|---|---|---|---|---|---|
| 1 | Bellemare et al. 2020, Nature 588:77 ([doi](https://doi.org/10.1038/s41586-020-2939-8)); Methods "Reward function", "Simulation benchmark"; Fig. 2a | Loon superpressure balloon, station keeping. 2-day trials, 3-min steps | 1 inside ρ=50 km; outside, c_cliff·2^(−(Δ−ρ)/τ) with τ=100 km and c_cliff=0.4; multiplied by a power factor f_ω = 0.95−0.3ω | TWR50, the fraction of time within 50 km. Benchmark: 5 sites × 100 dates (2000–2015, training years 2005–10 excluded) × 12 seeds = 6,000 flights, stratified by difficulty | Reward target range U (30–70 km), c_cliff (0–1) and τ (0–400 km) were varied *while the score stayed TWR50* (Fig. 2a). Network size also varied | Radius of 50 km, set by ground-link communication range (main text). Trial length fixed at 2 days |
| 2 | BLE code, `env/balloon_env.py` (`perciatelli_reward_function`) and `eval/suites.py` ([repo](https://github.com/google/balloon-learning-environment)) | Station keeping. 960 steps × 3 min = 48 h | Same reward. `station_keeping_radius_km` (default 50), `reward_dropoff` 0.4 and `reward_halflife` 100 are constructor arguments | TWR over fixed seed suites: big_eval = seeds 0–9,999; medium_eval = 0–999; small/tiny suites; 5 difficulty strata | Radius is exposed as an option | Suites are fixed lists of seeds with 960 steps |
| 3 | Pasetsky et al. 2025, arXiv:2511.07761 ([pdf](https://arxiv.org/pdf/2511.07761)); §III (objective), §IV (protocol), Table II | BLE station keeping over 48 h (2011–2014, lat ±10°) | Planner cost: a smooth surrogate of TWR with R=50 km plus a power penalty | TWR, RL reward and power-safety violations, as mean ± 95% CI over 10k BLE seeds | Horizon, replan interval, number of initializations, model fidelity | Evaluated on the BLE suites. **Perciatelli44 scores 31.78% TWR on BLE seeds 0–9,999, against 55.1% on Loon's internal benchmark (source 1).** FOMPC scores 39.43% |
| 4 | Schuler et al. 2025, arXiv:2502.05014 ([pdf](https://arxiv.org/pdf/2502.05014)); §2 env, Reward Functions (Eqs. 2–4), Table 4 | Solar balloon (SHAB-V), SW USA, 150×150 km arena. 20 h episodes, 1-min steps | Loon reward vs piecewise (2.0 within 25 km, 1.0 within 25–50 km, then decay) vs Euclidean. The piecewise version was best | TWR50, plus TWR25/TWR75 during training. Evaluation: 5,000 episodes per month. Mean TWR50: Jan 20%, Apr 39%, Jul 51%, Oct 31% | Reward form; evaluation month | Power is ignored ("vent continuously"). Training-seed spread not reported (SD is across episodes) |
| 5 | Haroon & Schuler 2025, arXiv:2510.03823 ([pdf](https://arxiv.org/pdf/2510.03823)); §4 setup, Eqs. 8–11, §5 Figs. 6–9 | Multi-balloon coverage. Disk R=150 km (3×50). 48 h at 1 min (2,880 steps). July, SW USA | R_team = 10·(N_within/N) + 3·min(mean pairwise separation / d_target, 1), with d_target = R/√N; the separation term applies only when ≥2 agents are inside | Group TWR (inside the disk) and a separation ratio, plus "supplementary" coverage metrics with a 50 km footprint per balloon: binary ever-covered area, and mean coverage over time with the heatmap capped at the episode length, so overlap is not double-counted | Fleet size 4, 6, 11. QMIX vs a Voronoi/Lloyd baseline | Footprint of 50 km and region of 150 km are fixed. The authors say the coverage metrics are not what QMIX optimizes, and QMIX loses to Voronoi on coverage over time. No seed spread reported |
| 6 | Rossi et al. 2023, Acta Astronautica / arXiv:2303.02104 ([pdf](https://arxiv.org/pdf/2303.02104)); §2 (p. 6–7), §3.2.4 rewards, §5 Tables 2–5 | Venus balloon teams revisiting detected volcanic events. 60 days | Positive reward for the probability of being within 50 km of an event, a small energy cost per altitude change, and a large penalty outside the altitude bounds | **Distinct events visited** and **total visits**, where a visit is a balloon within 50 km. 1,000 trials per scenario, mean ± SD | Fleet size, detection radius (0.2×–1.4×), event frequency (0.05× and up), autonomy mode | Visit radius 50 km. Revisits are rewarded, and the authors flag that this can make balloons pile onto the same event |
| 7 | Saunders et al. 2023, arXiv:2303.01173 ([pdf](https://arxiv.org/pdf/2303.01173)); §IV | Latex balloon with vent and ballast. 3-day episodes, ERA5 | Distance-based (Loon-style) reward | TWR50 ≈ 25% | Resources (vent and ballast limits) | — |
| 8 | Saunders et al. 2024, arXiv:2403.10784 ([pdf](https://arxiv.org/pdf/2403.10784)); abstract, §III, Table I | Same platform | Step reward (flat inside the radius) vs Tanh (rises toward the centre) | Steps within 50 km on unseen data: Step 14.11 vs Tanh 23.20; fraction reaching the region 0.29 vs 0.49 | Reward form | **A flat-inside reward was gamed by flying near the edge, and the policy generalized worse.** |

## What this supports

1. **Proxy reward ≠ mission score is the field norm** (cited: 1, 4, 5, 6, 8). Loon tuned the reward radius, cliff and decay while always scoring TWR50.
   - Our raw-TWR50 score therefore matches the precedent.
   - Reward shaping (cliff, decay, inner radius, power factor) belongs in trainer config, not in the mission definition.
   - Shaped rewards can beat the raw indicator as a training signal (1, 4, 8). That is a training choice and should be reported as one.
2. **Comparability is poor across papers** (cited: 1 vs 3). The same Perciatelli44 policy scores 55.1% on Loon's benchmark and 31.8% on BLE's suite.
   - Horizons differ: 20 h, 48 h, 72 h, 60 days.
   - Seasons, regions and balloon types also differ.
   - So raw scores are comparable only under a fixed seed/date suite. A fixed 48 h reference set is the right unit, and we should not claim cross-paper comparisons of numbers.
3. **Normalization: no source normalizes the mission score** (cited: 1–6). They report the raw fraction or count and add context:
   - baselines: random, passive drift, StationSeeker, Voronoi;
   - an estimated ceiling (Loon: 56.8% upper estimate, Methods);
   - difficulty strata (Loon/BLE stratify dates by baseline score).
   - Assumed recommendation: report raw scores next to a passive-drift baseline and a simple heuristic. Don't make a normalized score primary.
4. **Coverage scoring** (cited: 5). Haroon offers three different "coverage" numbers. "Mean coverage over time", with overlap counted once, matches our reference; "ever covered" (binary) is a different, easier metric.
   - Assumed: with 4 footprints of 100 km in a 500 km disk, the best instantaneous union is 4·100²/500² = 16% of the disk.
   - Haroon's 4×50 km in 150 km gives 44%.
   - Raw values will look low. Report them with a passive baseline, or state the ceiling in the caption.
5. **Targeted-observation scoring** (cited: 6). Rossi distinguishes *distinct* sites from *total* visits and warns that rewarding revisits causes pile-ons.
   - Assumed: our score should count each (site, opening) once; it should not reward dwell time or several balloons over one site.
   - The 50 km visit radius matches Rossi's.
   - No Earth-stratosphere RL paper with scheduled openings was found.

## Minimal custom options: keep / defer

Keep, because a prior study varied it or a library exposes it:
- **Horizon (episode length)**: 20 h (4), 48 h (1, 2, 3, 5), 72 h (7), 60 days (6). It is the main reason scores differ across papers.
- **Station radius**: exposed in BLE (2). Loon tied it to communication range (1).
- **Number of balloons**: Haroon used 4, 6 and 11 (5); Rossi varied fleet size (6).
- **Region and footprint radii for coverage** (5).
- **Number of sites and visit radius for observation** (6).
- **Start date/region sampling**, i.e. the seed suite: every source fixes or stratifies it.

Keep only as trainer config, outside the mission spec:
- reward shaping (cliff, decay, inner radius, Tanh, power factor);
- dispersion and separation terms.

Defer, because no evidence it is needed or it adds scope:
- power or resource constraints (balloon-specific: 1 uses them, 4 ignores them);
- detection and event dynamics (6);
- heterogeneous fleets;
- binary "ever covered" area;
- normalized or oracle-fraction scores;
- separation ratio as a score;
- TWR25/TWR75 variants (diagnostics only).

## Limitations of this evidence

- None of the sources reports spread across *training* seeds; the reported SD and CI are across episodes (1, 3, 4, 6).
- Haroon (5) is a single month and region, with no CI.
- Rossi (6) is about Venus with a probabilistic wind model, so it is an analogy for targeted observation, not a direct precedent.
- The Nature figures were read from the author-hosted PDF copy; the Fig. 2a axis ranges come from the axis labels.
