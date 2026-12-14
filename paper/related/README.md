# Related work evidence bank: BalloonGym and its neighbours

Compiled 2026-12-14. This is an evidence bank, not paper prose. BibTeX for every cited row is in
[candidates.bib](candidates.bib). Keys already in `paper/references.bib` (`loon`, `ble`, `mpc`, `coverage`, `visits`,
`cbottle`, `era5`) are reused here and not duplicated.

**Labels**

| Label | Meaning |
|---|---|
| **[C]** | Cited. I opened the source in this session: the BLE source at the GitHub commit below, the GitHub API, or the page/PDF itself. |
| **[C-w]** | Cited. A search worker in this session opened the page on 2026-12-14 and quoted it. The link is given. I did not re-open it. Re-open before quoting numbers in the paper. |
| **[M]** | Measured by me. The method is stated. |
| **[A]** | Assumed or inferred. Not checked against a source. |
| **[L]** | Lead only: search snippet or bibliographic metadata. Do not cite until read. |

BLE source links point to commit `72082fe` (2022-12-19). That is the current `master` of
`google/balloon-learning-environment`, checked with the GitHub API. The repo is **archived** (`archived: true`, GitHub API, 2026-12-14) **[C]**.
`BLE/` below abbreviates
`https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/`.

---

## 0. Most decision-relevant findings

1. **Loon already tested on held-out historical years, so BalloonGym cannot claim to be the first historical-weather test.**
   - **Training:** the Nature paper trained on ERA5 2005–2010 in the tropics, with procedural noise.
   - **Simulation benchmark:** "One hundred dates selected from 2000 to 2015 … omitting training dates (2005–2010), each with 12 random seeds", at 3 sites in Peru and 2 in Kenya, for 6,000 flights **[C]** ([Nature PDF text](https://doi.org/10.1038/s41586-020-2939-8), Methods, "Simulation benchmark").
   - **What BLE changed:** BLE, the public release, replaced this with a VAE generator and seed-based suites. The historical-year test was never released.
   - **What BalloonGym can claim:** an *open, shared* historical-year test with *any* training source, plus fleet tasks.
2. **BLE's forecast error is small.**
   - In BLE, the agent's forecast *is* the VAE field. The "true" wind is that field plus simplex noise ([BLE/env/wind_field.py#L125-L145](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/wind_field.py#L125-L145)) **[C]**.
   - I measured that noise at **≈1.0 m/s s.d. per component** (u: 1.036 m/s; 10,000 samples) **[M]**. Method: I re-implemented BLE's harmonic weights and `NOISE_MAGNITUDE` with `opensimplex==0.3`, which BLE pins (`<=0.3.0`). The script is `noise_std.py` in this session's scratchpad.
   - For comparison:
     - ERA5 differs from Strateole-2 balloon winds at 18–21 km by **3.76 / 3.24 m/s** s.d. (zonal / meridional) **[C]** ([Cadiou et al. 2026](https://acp.copernicus.org/articles/26/1665/2026/)).
     - BalloonGym assumes 3.2 m/s per component for day-old wind.
   - So BLE flights see near-perfect forecasts, and the comparison is fair only if the paper says so.
3. **BLE's generated weather is a 1000 km box, 48 h long, with 10 pressure levels, and it ignores date and place** **[C]**.
   - **Grid:** 21×21 points over ±500 km, 10 pressure levels spaced evenly over 50–140 hPa, and 9 times over 48 h (6-hourly) ([BLE/generative/vae.py#L27-L38](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/generative/vae.py#L27-L38)).
   - **Outside the box** the winds are clamped to the boundary values, and **after 48 h** time "boomerangs" back and forth ([BLE/env/grid_based_wind_field.py#L135-L180](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/grid_based_wind_field.py#L135-L180)).
   - **The sampler ignores `date_time`.** It draws a 64-d latent and decodes it ([BLE/env/generative_wind_field.py#L52-L64](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/generative_wind_field.py#L52-L64)).
   - The paper's "one local box" is correct. Add "no season or location conditioning".
4. **What BLE's VAE was trained on is not documented by Google.**
   - The training dataset is the TFDS `ble_wind_field` dataset: "Historical wind field dataset for the Balloon Learning Environment", with 290,000 fields of shape (21, 21, 10, 9, 2). It cites ERA5 but states no years or region **[C]** ([TFDS catalog](https://www.tensorflow.org/datasets/catalog/ble_wind_field)).
   - The blog says only "trained on historical data" **[C]** ([Google Research blog, 2022-02-17](https://research.google/blog/the-balloon-learning-environment/)).
   - He et al. 2025 state "tropical region (25° N to 25° S) over 2005 to 2010". That matches the *Nature* training set, and they give no BLE source for it **[C-w]**. Treat it as unverified for the VAE.
   - Say "trained on ERA5-derived historical fields" and no more.
5. **TWR50 numbers are not comparable across BLE, Loon and BalloonGym.**
   - BLE starts each balloon 0–200 km from the station, with distance drawn from a Beta(1.2, 2.0) distribution scaled to 200 km ([BLE/env/balloon_arena.py#L245-L247](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/balloon_arena.py#L245-L247)) **[C]**. Loon did the same **[C]**.
   - BalloonGym launches at the station.
   - Do not put our TWR50 next to BLE's Perciatelli44 (31.78%, Pasetsky et al.) or Loon's 55% without this caveat.
6. **cBottle has 8 wind levels, not 2.** The paper's sentence is still right.
   - The levels are 1000, 850, 700, 500, 300, 200, 50 and 10 hPa **[C-w]** ([arXiv 2505.06474 v2, Table 2](https://arxiv.org/abs/2505.06474); Earth2Studio lexicon). Our own `docs/cbottle-2026-10-21.md` agrees.
   - "Only two wind heights near the balloon, 50 and 200 hPa" is therefore correct. Consider naming 10 hPa (≈31 km) so a reviewer doesn't think we missed it.
7. **Closest competitors are not BLE users.**
   - **RLHAB**, by the U.S. Naval Research Laboratory (Schuler et al. 2025; Haroon & Schuler 2025/26), observes ERA5 as the forecast and moves the balloon in synthetic radiosonde-derived "true" winds. The work includes station keeping (DQN) and **fleet area coverage with QMIX** **[C]** ([arXiv 2510.03823](https://arxiv.org/abs/2510.03823)).
   - **Wang & Liang** (IEEE T-ASE 2026, multi-agent RL coverage) is another fleet competitor **[L]**.
   - The paper calls our fleet tasks "provisional". It must cite these as prior learned-controller work on coverage.
8. **Only 4 papers run BLE in total** **[C-w]**.
   - The search used Semantic Scholar citers of the Nature paper, plus full-text grep of 290 arXiv citers.
   - The four are Agarwal et al. 2022, Saunders et al. 2023 (extension), He et al. 2025, and Pasetsky et al. 2026.
   - All are single-balloon. All test on generated weather, except Saunders' ERA5 extension.
   - None compares training wind sources on a common test.

---

## 1. BLE fact sheet

| Item | Fact | Label / source |
|---|---|---|
| Publication form | No paper or tech report. There is a software citation (v1.0.0, Dec 2021) and the blog post *The Balloon Learning Environment* (Greaves & Castro, 2022-02-17). The README asks users of `ble_wind_field` to cite ERA5. | [C] repo README; [C] [blog](https://research.google/blog/the-balloon-learning-environment/) |
| Maintenance | Archived on GitHub; last commit 2022-12-19 (`72082fe`). | [C] GitHub API |
| Wind generator | A VAE with a 64-d Gaussian latent and MLP decoder (3×1000 hidden), checkpoint `offlineskies22`. Each reset decodes one full 4-D field. | [C] [BLE/env/generative_wind_field.py#L44-L64](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/generative_wind_field.py#L44-L64), [BLE/generative/vae.py](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/generative/vae.py) |
| Generator training data | TFDS `ble_wind_field`: 290,000 historical fields of shape (21, 21, 10, 9, 2), 79.5 GiB. It cites ERA5. **Years and region are not stated anywhere official.** | [C] [TFDS](https://www.tensorflow.org/datasets/catalog/ble_wind_field); the blog says "historical data" [C] |
| Conditioning | None. `date_time` is passed to the sampler but unused. Every sample comes from the same unconditional distribution. | [C] code |
| Spatial extent | ±500 km square, 21×21 grid (50 km spacing). Outside it, values are clamped to the boundary. | [C] [vae.py#L27-L38](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/generative/vae.py#L27-L38), [grid_based_wind_field.py#L155-L161](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/grid_based_wind_field.py#L155-L161) |
| Vertical | 10 levels spaced evenly over 5–14 kPa (1 kPa apart). The agent's features interpolate to 181 levels (50 Pa apart). Nature: 5–14 kPa ≈ "15–20 km equivalent altitude". | [C] vae.py; [features.py#L283](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/features.py#L283); Nature [C] |
| Time | 9 slices over 48 h (6-hourly). Beyond 48 h, time reflects back and forth ("boomerang"). | [C] [grid_based_wind_field.py#L163-L180](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/grid_based_wind_field.py#L163-L180) |
| Forecast vs truth | The forecast is the VAE field. The truth is the forecast plus simplex noise, with 5 harmonics per component and independent seeds for u and v. | [C] [wind_field.py#L113-L145](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/wind_field.py#L113-L145), [simplex_wind_noise.py](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/simplex_wind_noise.py) |
| Noise size | ≈1.0 m/s s.d. per component. The harmonics' time scales run 3.8 h to 245 h. | [M] (see §0.2); harmonic table [C] |
| Agent's wind estimate | A GP on (forecast − measured) error: Matérn ν=0.5 kernel, σ = 3.6 m/s, 357 km, 326 Pa and 9.6 h length scales, noise variance 0.05. Queried on 181 levels. | [C] [wind_gp.py#L33-L38](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/wind_gp.py#L33-L38) |
| Observation | 1099-d vector: 3×(2·181−1) wind-column features plus 16 ambient variables. | [C] docs/environment.rst; features.py |
| Episode | 960 steps of 3 min = 48 h. Station at a random lat in [−10°, 10°] and lng in [−175°, 175°]. Start date uniform over 2011–2014; it affects only the sun and atmosphere, not the winds. | [C] [suites.py#L39-L43](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/eval/suites.py#L39-L43), [utils/sampling.py#L56-L68](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/utils/sampling.py#L56-L68) |
| Start position | 0–200 km from the station, distance ∼ 200·Beta(1.2, 2.0). | [C] [balloon_arena.py#L245-L247](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/balloon_arena.py#L245-L247) |
| Task, metric | Station keeping within 50 km. TWR50 is the fraction of time within 50 km. The training reward is 1 inside, 0.4·2^(−d/100 km) outside, with a power penalty. | [C] docs/about.rst; [balloon_env.py#L44-L96](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/balloon_env.py#L44-L96) |
| Eval protocol | Fixed seed suites (`big_eval` = seeds 0–9999, `medium` 1000, `small` 100, `tiny` 10, `micro` 1), plus 5 difficulty "strata" seed lists. Every suite uses generated weather; no historical replay. CLI wind options are `generative` (default) or `simple`. | [C] [suites.py](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/eval/suites.py); [eval.py#L38-L40](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/eval/eval.py#L38-L40) |
| Custom winds | `BalloonEnv(wind_field_factory=...)` accepts any `WindField` subclass. Saunders et al. built an ERA5 extension this way. | [C] [balloon_env.py#L119](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/env/balloon_env.py#L119); [C-w] Saunders 2023 |
| Agents | `random`, `mlp`, `dqn`, `quantile` (QR-DQN), `finetune_perciatelli`, `perciatelli44` (Loon's production-derived policy), `station_seeker`, `random_walk`, and `acme_eval_agent` (Acme QR-DQN). | [C] [agent_registry.py#L40-L54](https://github.com/google/balloon-learning-environment/blob/72082feccf404e5bf946e513e4f6c0ae8fb279ad/balloon_learning_environment/agents/agent_registry.py#L40-L54) |
| Balloon model | Superpressure balloon with a ballonet and ACS pump, battery, solar panels, day/night power constraint, and a safety layer. Failure modes are power loss, low altitude, and superpressure out of range. | [C] docs/about.rst |
| Fleet | Single balloon per environment. (`generated/multi_balloon.mp4` is a visualisation.) | [C] code; [A] that no multi-agent API exists beyond rendering |
| Reference numbers | Perciatelli44: 31.78 ± 0.60% TWR50 on 10,000 seeds. First-order MPC: 39.43 ± 0.65% (Pasetsky et al. 2026). | [C-w] [arXiv 2511.07761](https://arxiv.org/abs/2511.07761) |

**Loon (Nature 2020), for contrast** **[C]**, from the PDF text, doi [10.1038/s41586-020-2939-8](https://doi.org/10.1038/s41586-020-2939-8):
- **Training winds:** "ERA5 provides baseline winds that are modified with procedural noise … emulate forecasting errors."
- **Training sampling:** start dates and places uniform over 2005–2010 and latitudes −25° to 25°. Configurations "lacking wind diversity are rejected."
- **Benchmark:** 6,000 flights on held-out 2000–2015 dates at 5 sites, stratified by StationSeeker difficulty.
- **Agent's wind estimate:** a GP blends ECMWF forecasts with measurements.
- **Simulation benchmark score:** 55.1% TWR50, against 40.5% for StationSeeker.
- **Pacific experiment:** 39 days, 17 Dec 2019 to 25 Jan 2020, 2,884 flight hours. The 25th-percentile TWR50 over 3-h periods was 72%, against 39% for StationSeeker.

---

## 2. Balloon and HAP control work

Abbreviations: SK = station keeping; P2P = point to point; Cov = area coverage; Obs = targeted observation.

| Work | Task | Training wind | Test wind | Historical test? | Fleet | Lacks vs BalloonGym | Label |
|---|---|---|---|---|---|---|---|
| Bellemare et al. 2020, Nature (`loon`) | SK, QR-DQN | ERA5 2005–10, tropics, plus procedural noise | ERA5 2000–15 minus training years, 5 sites, plus noise; real Pacific flights | **Yes** (held-out years) plus real flight | Single | Closed simulator and data; one training source | [C] |
| BLE (`ble`, `greaves2022bleblog`) | SK | VAE generator | Same generator, seed suites | No | Single | No historical test; no source comparison; archived | [C] |
| Agarwal et al. 2022, NeurIPS (`agarwal2022reincarnating`) | Generic RL (BLE as testbed) | BLE default | BLE 10k seeds | No | Single | 2 runs; BLE weather only | [C-w] [arXiv](https://arxiv.org/abs/2206.01626) |
| Saunders et al. 2023, IROS (`saunders2023resource`) | SK, latex balloon, SAC | ERA5 Nov 2022–Jan 2023 at one point, plus simplex noise (BLE extension) | Same period | No split described | Single | One site and season | [C-w] [arXiv](https://arxiv.org/abs/2303.01173) |
| Saunders et al. 2024, IROS (`saunders2024launch`) | SK plus launch-site BO | ERA5 Nov 2022–Jan 2023 | ERA5 Feb 2023 | **Yes** (one month) | Single | One site, one month | [C-w] [arXiv](https://arxiv.org/abs/2403.10784) |
| Schuler et al. 2025, IEEE Aerospace (`schuler2025seasonal`) | SK, DQN, vented solar balloon | Observes ERA5; moves in radiosonde-derived synthetic winds | Same kind, Jan/Apr/Jul/Oct 2023, SW US | Synthetic truth | Single | Test truth synthetic; one region; no source comparison | [C-w] [arXiv](https://arxiv.org/abs/2502.05014) |
| Haroon & Schuler 2025/26 (`coverage`) | **Cov**, QMIX vs Voronoi | Observes ERA5; moves in radiosonde-derived synthetic winds | Same, July, SW US | Synthetic truth | **Fleet** (4/6/11) | One month and region; synthetic truth | [C] [arXiv](https://arxiv.org/abs/2510.03823); IEEE Aerospace 2026 venue [C-w] |
| Pasetsky et al. 2026, ICRA (`mpc`) | SK, gradient MPC | none (planner) | BLE VAE plus noise, 1k/10k seeds | No | Single | BLE weather only; ablates the planner's wind-model fidelity | [C-w] [arXiv](https://arxiv.org/abs/2511.07761) |
| He et al. 2025, Electronics (`he2025path`) | P2P in BLE, QR-DQN | BLE VAE | BLE seeds | No | Single | Non-standard metric; BLE only | [C-w] [MDPI](https://doi.org/10.3390/electronics14010204) |
| Rossi et al. 2023, Acta Astronautica (`visits`) | **Obs** (Venus volcanism), MDP | Venus GCM statistics | Same GCM | No (model weather) | **Fleet** (1–5 plus orbiter) | Venus; train and test from one model | [C-w] [arXiv](https://arxiv.org/abs/2303.02104) |
| Fan et al. 2024, Electronics (`fan2024soo`) | SK, SOO planner plus learned forecasts | ERA5 (forecast nets), 30–100 hPa, 4 levels | "True wind field", source not named, Mar/Aug 2023 | Unclear | Single | Test source unstated | [C-w] [MDPI](https://doi.org/10.3390/electronics13204032) |
| Brown, Linz & Leidich 2024, Sci. Rep. (`brown2024viability`) | SK feasibility, tree search | ERA5 2018–22 (perfect information) | Same; GFS replanning on a subset: 435 vs 67 km mean miss | Historical, oracle | Single | No learning; shows how much forecast error costs | [C-w] [PMC](https://doi.org/10.1038/s41598-024-71445-9) |
| Brown & Leidich 2025, Commun. Earth Environ. (`brown2025goldilocks`) | Background: wind diversity by altitude, 2020–24 | — | — | — | — | Supports the 16–21 km band choice | [C-w] [doi](https://doi.org/10.1038/s43247-025-02526-4) |
| Jeger et al. 2024, IEEE RAM (`jeger2024outdoor`) | P2P, SAC, low-altitude real flights | Measurements plus NWP encoding | 6 real outdoor flights | Real flight | Single | Not stratospheric; small scale | [C-w] (abstract/summary only) |
| Cândido et al. 2025, Aerospace (`candido2025weather`) | P2P, A*, weather balloon | ERA5 (horizontal), NOAA (vertical) | Case studies 2022 | Historical | Single | No learning; no protocol | [C-w] |
| Sponaugle & Pereira 2025, Appl. Sci. (`sponaugle2025flow`) | P2P, RRT-like | Venus LMD database, analytic flows | Same | No | Single | Venus/analytic only | [C-w] |
| Xie et al. 2022, J. Phys. Conf. Ser. (`xie2022receding`) | SK, tree search | not stated | — | — | Single | Unknown wind source | [C-w] (abstract) |
| Gannetti et al. 2023, MetroAeroSpace | SK, DQN | simulation | "real historical data" (ERA5 per Schuler) | Yes? | Single | — | [L]/abstract only |
| Harry, Guay & Wang 2025, IEEE Aerospace | Navigation and SK, extremum seeking | none | NOAA "real wind data" | ? | Single | — | [L]/abstract only |
| Waterman & Guay 2025, arXiv 2511.22123 | SK, reduced-order MPC, "parallels" BLE setup | ERA5 | ERA5 | ? | Single | — | [C-w] (cites BLE, does not run it) |
| Nguyen et al. 2026, ICRA | SK, POMDP plus sliding mode | "real-wind field constraints" | ? | ? | Single | — | [L] |
| Wang & Liang 2026, IEEE T-ASE | **Cov**, multi-agent RL (ARSCL), superpressure | not in abstract | — | ? | **Fleet** | Read before submission | [L] |
| Bai et al. 2025, Aeronaut. J.; Du et al. 2022, ASR | **Cov**, Voronoi | "real wind field" | — | ? | **Fleet** | — | [L] |
| Xu et al. 2022, ASR; Liu et al. 2022, AST; Bai et al. 2025, ASR | SK with RL (Chinese HAP groups) | "real wind fields" (ERA5?) | ? | ? | Single | — | [L] (paywalled) |
| Wolf et al. 2010, ICRA (`wolf2010probabilistic`) | P2P under uncertain wind (Titan) | — | — | — | Single | Pre-2019 background | [C-w] (metadata plus NASA brief) |

**Pattern** **[A]**, a synthesis of the rows above:
- Every BLE user tests in generated weather.
- Every non-BLE learner uses one ERA5 slice or radiosonde-derived synthetic truth, at one site or region.
- No work trains on several wind sources and scores all of them on a shared historical test.
- Learned-controller fleet work exists (Haroon & Schuler; Wang & Liang), so "fleet" alone is not novel. A *shared historical test for fleet tasks* is.

---

## 3. Benchmark precedents

| Work | Train on → test on | What to borrow | Label |
|---|---|---|---|
| **Building2Building**, Taboga et al., RLJ 7 / RLC 2026 (`taboga2026building2building`) | A parametric EnergyPlus generator, 6000 buildings, 90/10 split stratified by location. The test set is *simulated* held-out buildings, not real ones. | Split stratified by location; one benchmark setting per source of variation; score normalised by a rule-based controller; per-building specialist as upper bound; bootstrap s.e. Contrast: our test is historical, theirs generated. | [C] [RLJ page](https://rlj.cs.umass.edu/2026/papers/Paper103.html) (abstract); split details [C-w] (PDF) |
| **Chargax**, Ponse et al., RLJ 6 / RLC 2025 (`ponse2025chargax`) | PPO trained on one year of real Dutch prices (2021, 2022 or 2023), evaluated on all three | A train-year × test-year matrix; an exogenous-data plug-in ("users can use their own data"); a rule-based baseline. Finding: training on 2021/2023 beat training on 2022 when tested in 2022. A precedent for year-to-year variance being large. | [C-w] [RLJ](https://rlj.org/papers/ponse2025chargax) |
| **POBAX**, Tao et al., RLJ 6 / RLC 2025 (`tao2025benchmarking`) | Simulated only | A "memory improvable" criterion: a domain is valid if more state information measurably helps. Analogue: a wind-detail ablation must open a measurable gap. 30 seeds, 95% CIs. | [C-w] [RLJ](https://rlj.org/papers/tao2025benchmarking) |
| WOFOSTGym, Solow et al., RLC 2025 (`solow2025wofostgym`) | Historical NASA POWER weather years as episodes; 15 evaluation years | Historical weather years as the test; weather shared across farms | [C-w] |
| JL-GAT, Turnau et al., RLC 2025 (`turnau2025joint`) | CityFlow → SUMO, explicitly a "sim-to-sim setup to mimic a sim-to-real deployment" | Wording for "historical weather, not real flight" | [C-w] |
| Patterson et al., RLC 2024 (`patterson2024cross`); Coblin et al., RLC 2026 (`coblin2026dynamics`) | — | One hyperparameter setting across environments; select settings without touching the test data (matches the AGENTS.md "no 2022 selection" rule) | [C-w] |
| Hamed et al.; Pleiss et al.; Escamilla et al., RLC 2026 | — | Wall-clock budgets under transfer; synthetic environments with known optimum, analogous to GP winds as a controlled source | [C-w] |
| **SustainGym**, Yeh et al., NeurIPS 2023 D&B (`yeh2023sustaingym`) | Historical data, or a 30-component GMM fit to it; agents trained on "original" and "shifted" data, both scored on shifted (2019 → 2021) | **The closest structural precedent:** a generator next to historical data, several training conditions, one common test | [C-w] |
| WFCRL, Bizon Monroc et al., NeurIPS 2024 D&B (`monroc2024wfcrl`) | FLORIS (low fidelity) → FAST.Farm (high fidelity); 25 fixed wind conditions | A fidelity-transfer ladder; fixed evaluation wind conditions | [C-w] |
| Gym4ReaL, Salaorni et al., arXiv 2025 (`salaorni2025gym4real`) | Chronological splits by year (dam: 52 training years / 13 test years) | Year-held-out test; rule-based baseline ladder | [C-w] |
| Smart Buildings Control Suite, Goldfeder et al., NeurIPS 2026 (`goldfeder2026smart`) | Real telemetry plus simulators derived from it | Pairing real data with simulators derived from it | [C-w] |
| **Wiggert et al.**, CDC 2022 (`wiggert2022navigating`) | Plan on the HYCOM *forecast*, fly in the *hindcast* (HYCOM or Copernicus); 1152 fixed missions over 18 start dates | **Closest flow-navigation analogue:** fixed date/place mission set; a second "truth" source to raise forecast error; success binned by forecast error | [C-w] |
| L2RPN, Marot et al., PMLR 2021 (`marot2021learning`) | Generated chronics → 24 hidden weekly test scenarios | A hidden fixed test; score anchored at do-nothing = 0 | [C-w] |
| BOPTEST, Blum et al., JBPS 2021 (`blum2021boptest`) | Fixed test periods chosen by a published rule; forecast-uncertainty levels | Rule-based choice of test windows; forecast-error levels as a benchmark axis | [C-w] (partly) |
| WeatherBench 2, Rasp et al., JAMES 2024 (`rasp2024weatherbench2`) | Fixed test year (2020) | Fixed test year; "not … a traditional benchmark challenge with a single leaderboard" | [C-w] |
| Procgen, Cobbe et al., ICML 2020 (`cobbe2020leveraging`); CARL, Benjamins et al., TMLR 2023 (`benjamins2023contextualize`); Kirk et al., JAIR 2023 (`kirk2023survey`) | Train levels/contexts → held-out ones | Vocabulary for train/test contexts. Kirk: "a purely procedural content generation approach to benchmark design is not conducive to progress", which supports a historical test. | [C-w] |
| Agarwal et al., NeurIPS 2021 (`agarwal2021deep`); Patterson et al., JMLR 2024 (`patterson2024empirical`) | — | Reporting: IQM, stratified bootstrap, performance profiles; empirical design | [C-w] |

**Structure we can borrow** **[A]**:
1. A train-source × test-window matrix (Chargax, SustainGym).
2. A rule-based anchor for normalised scores (Building2Building, L2RPN).
3. A "fidelity improvable" validity criterion (POBAX).
4. Forecast-error-binned results (Wiggert).
5. A fixed, rule-chosen test windows statement (BOPTEST, WeatherBench 2).

---

## 4. Fidelity, sim-to-real and generative weather

### 4a. Simulator fidelity and sim-to-real

| Work | Relevant finding | Label |
|---|---|---|
| Truong et al. 2022, arXiv 2207.10821 (`truong2022rethinking`) | "Lower (not higher) fidelity simulation" gave better sim2real transfer in navigation. A counterweight to "more wind detail is better". | [C-w] |
| Huang 2026, arXiv 2610.06874 (`huang2026turbulence`) | PPO quadrotor policies trained on five wind-fidelity levels, up to LES. Cheap discrete-gust randomisation ranked first; more realistic wind did not add robustness. **The closest analogue to our levels experiment**, and its result goes the other way. | [C-w] (preprint) |
| Wu, You & Du 2025, WSC (`wu2025caewind`) | RL drones trained on autoencoder-generated wind, tested in CFD wind: "seamless transferability". A precedent for train-on-generator, test-on-reference. | [C-w] |
| Kadian et al. 2020, RA-L (`kadian2020sim2real`) | Sim-vs-real correlation (SRCC) was 0.18 before tuning; agents exploited simulator flaws | [C-w] |
| Muratore et al. 2019 (`muratore2019assessing`) | "Simulation optimization bias": the optimiser exploits modelling errors | [C-w] |
| Tobin et al. 2017 (`tobin2017domain`); Peng et al. 2018 (`peng2018sim`); Chen et al. 2022 (`chen2022understanding`) | Domain and dynamics randomisation. The theory stresses history-dependent policies, which is relevant to wind-reading memory. | [C-w] |
| Zhao et al. 2020 (`zhao2020sim`); Muratore et al. 2022 review (`muratore2022robot`); Höfer et al. 2021 T-ASE (`hofer2021sim2real`, metadata only) | Surveys | [C-w] |
| Cutler et al. 2014, ICRA (`cutler2014reinforcement`); Khairy & Balaprakash 2022 (`khairy2022multifidelity`) | Multi-fidelity RL | [C-w] |
| Doering et al. 2023, CDC (`doering2023stranding`) | Daily replanning on imperfect forecasts stays safe even with large forecast errors | [C-w] |
| Oettershagen et al. 2017 (`oettershagen2017towards`) | Online correction of coarse NWP wind for UAV planning: 23% lower error | [C-w] |

### 4b. How good is ERA5 where our balloons fly? (the test yardstick)

| Work | Finding | Label |
|---|---|---|
| Cadiou et al. 2026, ACP (`cadiou2026strateole`) | Strateole-2 superpressure balloons, 18–21 km, 18°S–10°N, 25 flights 2019–2022. ERA5 wind error s.d. 3.76 (u) / 3.24 (v) m/s. 24-h trajectory error median 260 km, 10% above 600 km. Only a "modest decrease of 20% and 10%" since 2010. | [C] [ACP](https://acp.copernicus.org/articles/26/1665/2026/) |
| Podglajen et al. 2014, JGR (`podglajen2014assessment`) | Tropical lower-stratosphere reanalysis errors come from Kelvin/Yanai waves with vertical wavelengths under 5 km and too few observations | [C-w] (abstract) |
| Friedrich et al. 2017, ACP (`friedrich2017comparison`) | Loon vs reanalyses (pre-ERA5): difference s.d. 2.5–3.5 m/s, "increasing equatorward" | [C-w] |
| Hersbach et al. 2020 (`era5`) | ERA5 improved fit "in the troposphere, but not the stratosphere" | [C-w] |
| Ern et al. 2023 (`ern2023qbo`); Banyard et al. 2024 (`banyard2024aeolus`) | Aeolus vs ERA5. ERA5 is best among reanalyses in the lower stratosphere, but has 3–6 m²/s² less Kelvin-wave variance; the 2019/20 QBO disruption appears 5 days late | [C-w] |

Our radiosonde check (4.2 m/s RMS vector) sits in the same range as Cadiou's numbers. This supports the paper's framing of "consistency check, not validation" **[A]**.

### 4c. Generative and ML weather models

| Model | Gen.? | Wind levels relevant to 15–21 km | Training data | Label |
|---|---|---|---|---|
| cBottle, Brenowitz et al. 2025 (`cbottle`) | Diffusion | 8 levels; **200, 50, 10 hPa** in or near the band | ERA5 1980–2017; ICON 2020–24 | [C-w] |
| GenCast, Price et al. 2025 Nature (`price2025gencast`) | Diffusion ensemble | 13 levels; **50, 100, 150, 200** | ERA5 1979–2018 | [C-w] |
| GraphCast, Lam et al. 2023 Science (`lam2023graphcast`) | Deterministic | **37 levels, 1–1000 hPa** (dense in the stratosphere) | ERA5 1979–2017 | [C-w] |
| Pangu (`bi2023pangu`), Aurora (`bodnar2025aurora`) | Deterministic | 13 levels, 50–1000 hPa | ERA5 (Aurora: many sources) | [C-w] |
| FourCastNet v1 (`pathak2022fourcastnet`) | Deterministic | No winds above 500 hPa | ERA5 | [C-w] |
| ArchesWeatherGen (`couairon2024archesweather`) | Flow matching | 13 levels (list not confirmed) | ERA5 | [C-w] |
| NeuralGCM (`kochkov2024neural`) | Hybrid; stochastic variant | 32 sigma levels; output levels unverified | ERA5 | [C-w] |
| ACE2 (`wattmeyer2024ace2`) | Deterministic emulator | Top layer averages 50 hPa to model top; tropical stratospheric variability "does not have the correct period" | ERA5, SHiELD | [C-w] |
| HENS (`mahesh2025hens`) | SFNO huge ensembles | — | ERA5 | [C-w] |
| CorrDiff, StormCast (`mardani2023corrdiff`, `pathak2024stormcast`) | Diffusion, regional | Tropospheric or regional | — | [C-w] |

Generated data used for downstream training:
- Martin et al. 2025 (`martin2025longrange`) pre-trained a forecaster on 10,000+ simulated years: "synthetic pre-training providing improvements beyond ERA5-only training". This is a forecaster, not a controller.
- Wu et al. 2025 above.
- Wang et al. 2024 (`wang2024intelligent`) trained agricultural RL with a stochastic weather model.
- The classic stochastic weather generator is WGEN (`richardson1981stochastic`).
- **No paper found trains a controller on samples from GenCast, cBottle or a peer model** **[C-w]**, a negative result of the search. This supports novelty, but "we found none" is only as strong as the search.

---

## 5. Gaps a reviewer will poke

1. **"Loon already tested on held-out historical years."**
   - True (§0.1). Frame BalloonGym as the *open, shared* version, plus training-source comparison and fleet tasks.
   - Do not say "first historical test".
2. **"Why not plug ERA5 into BLE?"** Saunders et al. did. BLE accepts any `WindField`. The answer has to be:
   - the shared record format;
   - fixed test launches across sources;
   - fleet tasks;
   - BLE being archived (a weak argument; use it sparingly).
   - A concrete BLE-compatibility demonstration would help: BLE's generator as one training source, scored on our test. That run is still separate (box vs global learner).
3. **"Your forecast model is harder than BLE's; is the comparison fair?"**
   - BLE's forecast error is ≈1 m/s per component [M]. Ours is day-old wind with an assumed 3.2 m/s.
   - Any BLE-vs-BalloonGym score comparison must state this. It is also an argument *for* BalloonGym: Cadiou's 3.2–3.8 m/s is ERA5's error against truth in this band, and real forecasts are worse (Brown 2024: GFS replanning missed by far more).
4. **"ERA5 is not truth in the tropical lower stratosphere."**
   - Cadiou 2026, Podglajen 2014 and Hersbach 2020 all apply. ERA5 under-resolves waves with vertical wavelength under 5 km, the very structure the vertical-levels ablation probes.
   - Keep "historical weather, not real flight", and say ERA5 may *understate* vertical detail.
5. **"One test year is one QBO phase."**
   - Tropical stratospheric winds at 15–21 km are dominated by the QBO. 2019/20 had a QBO disruption (Banyard 2024, [C-w]).
   - Twelve 2022 windows are still one year. [A] I have not checked the QBO phases of 2019, 2021 and 2022. Do so before claiming generality.
   - Chargax shows cross-year effects can be large.
6. **"Station-keeping scores aren't comparable to BLE/Loon."** Their flights start 0–200 km out; ours start at the station. Say so wherever BLE or Loon TWR50 appears.
7. **"Kinematic balloon."** BLE models power, day and night, and safety layers; we don't. The prompt already asks for this. Cite BLE's failure modes.
8. **"Lower fidelity can transfer better."**
   - Truong 2022 and Huang 2026 found cheaper or randomised wind matched or beat realistic wind.
   - Our 2-vs-18 levels result goes the other way. Cite them as the expected objection. Note the 6-vs-18 gap is fragile (the paper already says so).
9. **"Fleet tasks are not new."** Haroon & Schuler (QMIX coverage), Wang & Liang (multi-agent RL coverage) and Rossi (targeted observation) exist. Our coverage and observation tasks are "provisional" with no learner, so cite these and claim only the shared historical test.
10. **"One algorithm, five seeds."**
    - Reviewers know Agarwal 2021 and Patterson 2024. Report intervals as planned.
    - Precedent: Reincarnating RL used 2 runs on BLE, so five is not unusual, but say why it is enough.
11. **"Tuned cBottle saw 13 years of ERA5."** The paper already flags this. SustainGym's GMM-vs-historical comparison is the closest precedent for how to present it.
12. **"Is the generator conditioned on date/place like ERA5 windows are?"**
    - BLE's VAE is unconditional (§0.3).
    - If BLE winds become a training source, matching "three windows" is not meaningful for it. Define its budget in samples or hours.

---

## 6. Leads not yet verified

- **Fleet coverage:** Wang & Liang, IEEE T-ASE 2026 (doi 10.1109/TASE.2026.3694500); Bai et al., Aeronaut. J. 2025 (doi 10.1017/aer.2024.149); Du et al., ASR 2022 (doi 10.1016/j.asr.2022.04.051).
- **RL station keeping (paywalled):** Xu et al., ASR 2022 (10.1016/j.asr.2022.05.006); Liu et al., AST 2022 (10.1016/j.ast.2022.107399); Bai et al., ASR 2025 (10.1016/j.asr.2024.09.052).
- **Other control papers:** Gannetti et al. 2023; Harry et al. 2025; Nguyen et al., ICRA 2026; Liu et al., RCAR 2024; Lyu & Yang, ICTC 2023; Qu et al., ICUS 2024; Hirai et al. 2025 (maritime coverage).
- **Missing citations:** Garg 2019, "Wind based navigation for zero-pressure stratospheric balloons using RL" (cited by Pasetsky; not found). The RLHAB code release location has not been checked.
- **Sinergym weather-noise feature; CityLearn splits;** Killer et al. 2023 and Hoischen et al. 2024 (ocean forecast vs hindcast).
- **Venue fields filled from Crossref or Semantic Scholar by workers, not opened:**
  - Saunders 2023 IROS (published title says "Latex", arXiv says "Helium");
  - Saunders 2024 IROS;
  - Schuler 2025 IEEE Aerospace;
  - Haroon & Schuler 2026 IEEE Aerospace (doi 10.1109/AERO66936.2026.11520127);
  - Pasetsky 2026 ICRA pp. 9903–9910 (doi 10.1109/ICRA57385.2026.11696375).
- **Suggested update to `references.bib`:** `coverage` and `mpc` once these venue fields are confirmed.

## Method notes

- **BLE facts** come from the local clone `~/Dev/balloon-learning-environment`. It sits at GitHub master `72082fe`, confirmed with `gh api`.
- **Loon Nature facts** come from `pdftotext` of the published PDF (gwern mirror of doi 10.1038/s41586-020-2939-8).
- **Literature search:** four search workers covered BLE users, other balloon/HAP control, benchmark precedents, and fidelity/weather models. A fetch worker covered the BLE blog, the TFDS page, and spot checks of Haroon, Cadiou and Building2Building. The BLE-user search covered 444 Semantic Scholar citers of Bellemare 2020 and full-text grep of every arXiv-available citer; Google Scholar may list more.
