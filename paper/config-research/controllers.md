# Controller configuration: evidence from prior balloon work

Web-only literature review, 2026-12-19. No repo code was inspected.
Labels: **cited** = read in the source (section given); **cited (summary)** = taken from a machine summary of the source's later sections, check before quoting; **assumed** = our inference or proposal.

## Sources

| # | Source | Link | Read |
|---|---|---|---|
| B20 | Bellemare et al. 2020, *Nature* 588:77–82, Loon RL station-keeping | https://doi.org/10.1038/s41586-020-2939-8 (text read from https://www.gwern.net/doc/reinforcement-learning/model-free/2020-bellemare.pdf) | main text + Methods, full |
| BLE | Balloon Learning Environment docs and source (repo archived Sep 2025) | https://balloon-learning-environment.readthedocs.io/en/latest/ , https://github.com/google/balloon-learning-environment | docs + `balloon_env.py`, `control.py`, `features.py`, `balloon.py`, `balloon_arena.py`, safety layers, `station_seeker_agent.py` |
| FOMPC | Pasetsky, Lin, Guo, Dean 2025, arXiv:2511.07761v1 | https://arxiv.org/html/2511.07761v1 | Secs. I–VI-B verbatim; appendix as summary |
| RLHAB | Schuler et al. 2025, seasonal station-keeping of short-duration HABs, arXiv:2502.05014v1 | https://arxiv.org/html/2502.05014v1 | Secs. I–IV start verbatim; results as summary |
| MARL | Haroon & Schuler 2025, distributed area coverage with QMIX, arXiv:2510.03823 | https://arxiv.org/abs/2510.03823 | full PDF text (grep-checked) |
| VB | Saunders et al. 2023, vent/ballast SAC, arXiv:2303.01173 | https://ar5iv.labs.arxiv.org/html/2303.01173 | full HTML |

Not read: Loon fleet-planning patents (e.g. US9275551, US9321517), Xu et al. 2022 (*Adv. Space Res.* 70:733), Du et al. 2019 (*Aerosp. Sci. Tech.* 92:644). These are leads only.

## 1. Actions: what is commanded vs what is applied

- **B20 (cited, Methods "Platform"):** "The controllers navigate by providing a periodically updated setpoint to the altitude-control system. The actions … (ascend, descend and stay) correspond to setpoints at the lowest-permitted, highest-permitted and current altitudes." So the real interface is an altitude **setpoint**. The three RL actions are a coarse subset of it.
- **B20 (cited):** "All controllers run within a safety layer … not permitted to use power in a way that would leave the balloon unable to maintain safety-critical functions, or … navigate to an altitude that would damage the system." The observation includes flags for altitude limits and power availability, so the policy learns inside the safety layer. **The applied command can differ from the requested one.**
- **BLE (cited, `control.py`, `balloon.py`):** `Discrete(3)`, `DOWN=0, STAY=1, UP=2`. `BalloonState` carries `power_safety_layer` (SOC floor 0.025, resume at 0.05, 30-min hysteresis; `power_safety.py`), `altitude_safety_layer` (floor 50,000 ft, 500 ft buffer; `altitude_safety.py`) and `envelope_safety_layer`. When the safety layer pauses navigation, the features show "navigation paused".
- **FOMPC (cited, Sec. IV-B5):** the plan is continuous `u ∈ [−1, 1]`, venting for u > 0 and pumping for u < 0. "This is a relaxation compared with the original discrete actions defined in BLE." Footnote 2: "Re-discretizing post-optimization yields similar time-within-radius performance." So the headline 24% gain did **not** depend on the continuous action.
- **RLHAB / MARL (cited, RLHAB Sec. II-C, Table I; MARL Table/Sec. IV-E):** ascend / maintain / descend, sampled as vertical rates: ascend N(1.80, 0.14) m/s, descend N(2.80, 0.30) m/s, stay N(0, 1.25) m/s.
- **VB (cited, Sec. IV.B–C):** continuous target altitude, time factor in [1, 5] and a float flag. A low-level rule converts these to a vent or ballast mass, with minimum quantities ("no action is taken" below them). Resources (sand, helium) are finite and observed.

## 2. Decision interval vs simulator step

| Source | Applied decision interval | Physics step | Internal planning step / horizon |
|---|---|---|---|
| B20 | 3 min ("inputs and emit commands at 3-min intervals") | not stated | OPD baseline: best T = 60 min, S = 100 Pa, horizon cap 33 h / 500 km. T = 3 min was "computationally infeasible"; T = 15 min gave 34.4% TWR50 |
| BLE | 180 s (`balloon.py` stride 3 min; docs show `time_elapsed=180 s`) | 10 s inner Euler steps (`simulate_step(stride=10 s)`). Wind at the balloon is sampled once per 3-min step (`balloon_arena.step`) | n/a |
| FOMPC | 3 min BLE step. Replans every 72 min (n = 24 steps) and applies the first 24 planned actions open-loop | internal model 18 × 10 s Euler substeps | 3-min plan step, 12 h horizon (H = 240) |
| RLHAB | 60 s step; no separate decision interval | 60 s | n/a |
| MARL | 1 min resolution, 2,880 steps ≈ 48 h | 1 min | n/a |
| VB | 20 min ("stride time Δt") | steady-state assumption between actions | n/a. Sec. V.B says 20 min "may not be sufficient" in strong winds |

Takeaway (assumed): the literature separates three clocks: physics substep (10 s to 60 s), applied decision (1 to 20 min) and internal plan step/horizon (3 to 60 min, up to 12 to 33 h). A **1-hour applied decision interval is not used by any prior station-keeping or fleet study we read.** The nearest precedents are internal planner steps (OPD T = 60 min; FOMPC 72-min open-loop replan). An hourly fleet reference is defensible as a **BalloonGym choice for a planner-level reference**, but it must be labeled as ours.

## 3. Observations

- **B20 / BLE (cited, B20 Methods "State encoding"; BLE `features.py`):** 1,099 dims = 16 ambient + 361 wind triples (uncertainty, relative bearing to station, magnitude) on 181 levels from 5 to 14 kPa in 50 Pa steps. The column is centred on the balloon's current altitude. Inaccessible levels get a "limit triple". The wind comes from a GP that blends own (and, in deployment, nearby balloons') measurements with the forecast as prior mean. The ambient variables are pressure, SOC, solar elevation, sin/cos solar cycle, sin/cos heading to station, squashed distance, last-command one-hot, nav-paused flags, excess energy, ACS power, and internal pressure ratio.
- **RLHAB (cited, Sec. II-D Table II):** altitude, relative distance and bearing, and a wind column {altitude, magnitude, relative bearing} × 7 levels between 20 and 150 hPa. ERA5 serves as the "forecast" and radiosonde-derived synthetic winds as the truth (Sec. II-A).
- **MARL (cited, Table I):** the own wind profile and state plus "positions, distances, altitudes, goal distances of teammates", and a coverage flag.
- **VB (cited, Sec. IV.B):** 25 levels × (speed, bearing error), plus 27 ambient features including resource levels.
- **Common core (assumed):** a forecast wind column relative to the balloon (speed, bearing relative to the goal, optionally uncertainty), distance and bearing to the goal, altitude or pressure, time of day / sun, and the power or safety state when power is modeled.

## 4. Controller memory

- **B20 / BLE (cited):** feed-forward QR-DQN (7 layers × 600 units). The only "memory" is the last command one-hot plus the GP's accumulated wind measurements, which act as a belief state ("we encode the uncertainty at each pressure level to provide an approximate belief state").
- **VB (cited):** feed-forward SAC with the last 3 altitudes, ascent rates and float actions stacked in.
- **RLHAB / MARL:** no stacking or recurrence mentioned.
- No source we read uses an RNN. Recurrence is **untested in this literature** and should be deferred.

## 5. Custom planners vs learned policies

- **B20:** StationSeeker (a heuristic that scores 181 levels and moves toward the best one; 40.5% TWR50) and OPD (tree search, best 51.6%) against RL (55.1% simulated; 79% vs 72% in the 39-day Pacific test, 2,884 vs 7,475 flight hours, 3-h periods). Caveat: the deployment site was favorable, and "controllers received observations from multiple other balloons."
- **FOMPC Table II (cited):** over 10k trials, TWR 39.43 ± 0.65% vs Perciatelli44 31.78 ± 0.60% (95% CI). 0.131 s/step vs 0.0011 s. Power-safety violations 8.70 vs 22.14. The planner sees the "current state x and wind model Ŵ" (forecast + a GP on its own forecast errors), **not the true wind**. The authors claim it has "the same information as Perciatelli44" (summary).
- **Interface precedent (assumed from the above):** a planner may plan internally at any step and horizon, but it must emit the env's command at the env's decision interval, see only what the policy sees, and pass through the same safety layer. Comparisons are then fair. This is how FOMPC and OPD were compared.

## 6. Centralized vs decentralized

- **B20 (cited, Methods):** hierarchical. "A fleet dispatch system assigns each balloon to a particular location, and a navigation controller brings it in the vicinity … before switching control to the station-keeping controller." Each balloon's station-keeper is a per-balloon controller. Information is shared only through the wind GP.
- **MARL (cited, Sec. III-A):** QMIX CTDE. "During execution, agents operate using only local observations and trained individual Q-networks," but local observations include teammates' states, and no communication model is used. Baseline: Voronoi + Lloyd's relaxation with a greedy altitude controller. Results are "similar" to the baseline (abstract). Group TWR ≈ 65–70% (summary). The paper notes it "requires complete retraining for different agent counts" (Sec. VI-B, summary). Team sizes are 4, 5, 6, 11/12 (inconsistent in the paper).
- Loon patents describe centralized fleet planners. They are not peer-reviewed and were not read.

## 7. Recommendation for BalloonGym (assumed unless cited)

**Smallest useful default set**
1. Action: discrete {down, stay, up}, held for the decision interval (BLE, B20, RLHAB, MARL). Keep the setpoint semantics (B20) so that up and down mean "toward the highest / lowest permitted altitude".
2. Decision interval: **3 min for station keeping** (B20, BLE, FOMPC). **1 h for the fleet reference** (our choice; see §2). Physics substep fixed and documented separately (BLE uses 10 s).
3. Observation: the forecast wind column relative to the balloon's altitude (magnitude, bearing relative to the goal), distance and bearing to the goal, altitude, and time of day; plus safety/power flags if power is simulated. Fleet: add teammates' positions and altitudes (MARL).
4. Memory: none beyond the last command (BLE).
5. Execution: per-balloon decisions (decentralized execution) as the default fleet interface, with an optional centralized planner that returns all balloons' commands at the fleet interval (Voronoi or Loon-dispatch style).
6. Planner hook: `plan(obs) -> command` at the env interval, with any internal horizon. The planner gets the same observation as policies and no true wind. Log both the **requested** and the **applied** command (after safety and clamping).

**Defer (custom or ablation, not default)**
- Continuous setpoint or `u ∈ [−1, 1]` actions (FOMPC showed no gain from it).
- GP wind uncertainty features (B20 core, but they need measurement streams).
- Frame stacking or RNN memory (only VB stacks; none use RNNs).
- Vent/ballast finite-resource actions (VB: 25% TW50, training curve only, no baselines or seeds).
- Communication limits between balloons (motivated in MARL but not modeled).
- Variable decision intervals (VB flags 20 min as too slow in strong winds; this is a sensitivity knob, not a default).

**Speculation to avoid stating as evidence:** that hourly decisions suit fleet tasks; that 3-min actions are necessary rather than inherited from Loon hardware; that decentralized policies scale across team sizes (MARL says retraining is needed).
