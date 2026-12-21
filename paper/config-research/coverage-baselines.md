# Fleet area coverage: which baselines to run (research note)

Research note for Section 5 of the paper. Written 2026-12-20. Sources: a literature search plus a reading of the repo code. No experiments were run.
Labels: **cited** means read in the source. **code** means read in this repo. **measured** means our runs (paper/missions/fleet_baselines.md). **assumed** means our inference or a proposal.

## Answer

Run a minimal set of three controllers:
1. **Drift.** Already run.
2. **Strongest practical planner: "steer+"**, a receding-horizon fleet planner. It extends the current steer in three ways:
   - it plans in the **shared belief** rather than in the raw persistence forecast;
   - it repeats the greedy best-response passes until no balloon changes its choice;
   - it scores two-segment altitude schedules, not just one held altitude.
3. **Strongest practical learner: MAPPO.** This is PPO with parameter sharing plus a **centralized critic**. The actor also gets the existing `features="drift"` inputs.

QMIX and a Voronoi/Lloyd baseline are optional. They should not be the headline. Every point below about expected gains is **assumed**. None of it has been measured on BalloonGym.

## What our two baselines actually do (code)

**steer** (`v2/balloongym/missions.py:297`):
- It runs **one** greedy pass over the balloons in a fixed order, once per hour.
- Each balloon picks one of 7 targets: stay where it is, or one of 6 evenly spaced levels. It holds that target for a 12 h prediction made in 30 min steps.
- Each balloon's score is the coverage it adds beyond what the others' current choices already cover, plus a 0.01 tie-break that pulls it toward the region.
- It plans in `wind.earlier`, the **uncorrected 24 h persistence forecast** (`fly()`, line ~355). It **does not use the fleet's shared wind readings**, which Table `tab:reference` lists as available.

**Shared PPO** (`train.py:196–300`, `sim/rl.py`):
- This is independent PPO with one shared network. In the literature this setup is called IPPO with parameter sharing.
- The actor and the value net are separate 2×64 tanh MLPs. Each balloon feeds its **own observation row** to both.
- The team reward (the increment in coverage) is copied to every balloon (`_advantages`, line 367). There is **no centralized critic**, so each balloon's value estimate cannot see the full fleet state. That makes it hard to tell which balloon's move earned the reward.
- Default observation (`features="base"`):
  - shared-belief mean and sd at each level of the balloon's column;
  - vectors to the region centre and to the other balloons;
  - the fleet's current coverage share and this balloon's own exclusive share.
- There is **no coverage map** and no predicted future displacement. The `drift` option adds forecast displacement at 6 h and 12 h, but it was not used in fleet3.
- Training budget: 2,000 iterations × 64 episodes × 48 hourly decisions. The settings are PPO defaults and were not tuned.

**Information asymmetry (code):** PPO sees the shared-belief posterior, but steer does not. The current gap (learned 0.093 ± 0.005 vs steer 0.115 on 2022, paired −0.021, **measured**) therefore holds even though steer is the one at the information disadvantage. Two explanations remain open:
- steer's 12 h lookahead is what wins;
- the learner is weak, for the reasons listed above.

Related evidence from fleet2 on targeted observation (**measured**): imitating steer with the same network and observation reached only about 0.065.

## Literature: what is actually demonstrated

| Source | What it shows | Exact result | Code | Scoring vs ours |
|---|---|---|---|---|
| Haroon & Schuler 2025, [arXiv:2510.03823](https://arxiv.org/abs/2510.03823) | QMIX (CTDE) for HAB area coverage in RLHAB | No results table, seeds or spread. Training gives "mean group TWR values near 65–70%". Sec. V-C: "The baseline [Voronoi+Lloyd, greedy altitude] … is better overall, regardless of the number of agents, at maintaining a higher mean group area coverage." Sec. V-D: "nearly identical performance … [on] metrics included in the QMIX reward." **cited** | None released | The metric is the share of balloons inside a 150 km region plus a separation score, not covered area. Teams of 4, 6 and 11. Discrete ascend/hold/descend every 1 min. ERA5 is the observed "forecast" and radiosonde-derived winds are the truth. Not comparable to our numbers. |
| Loon patent [US9635706B1](https://patents.google.com/patent/US9635706B1/en) (Bonawitz, X Development, filed 2013) | Fleet-level coverage planning: simulate the fleet under estimated winds, score against desired distributions, revise per-balloon policies by stochastic optimization (claim 3) or by trying alternatives for one balloon at a time and keeping the best (claim 4) | No numbers, and not peer-reviewed. **cited** | No | Desired counts per cell over phases |
| Bellemare et al. 2020, [Nature](https://doi.org/10.1038/s41586-020-2939-8) | Single-balloon station keeping. The real fleet used a dispatch layer on top of per-balloon controllers, with winds shared through a GP | RL beats StationSeeker and OPD. See `controllers.md`. **cited** | BLE | Station keeping, not coverage |
| Pasetsky et al. 2025 (FOMPC), [arXiv:2511.07761](https://arxiv.org/abs/2511.07761) | Gradient-based MPC through differentiable JAX dynamics, using the same information as the RL agent | TWR 39.43 ± 0.65% vs Perciatelli44 31.78 ± 0.60% (10k trials, 95% CI), at about 120× the compute per step. **cited** | sdean-group BLE fork (linked from the paper, not opened) | Single balloon, BLE |
| Molchanov et al. 2015, [ICRA](https://amolchanov86.github.io/pdf/molchanov15icra.pdf) | Depth-controlled ocean drifters use vertically stratified currents to spread out (coverage) or aggregate. This is the closest analogue to our setting outside balloons | Feasibility study in simulation only. **cited (abstract)** | No | Different domain |
| Singh, Krause, Guestrin, Kaiser 2009, [JAIR 34](https://jair.org/index.php/jair/article/view/10602) | Sequential allocation: running a single-robot planner for one robot after another, each given the paths already chosen, keeps the single-robot approximation guarantee up to a loss that does not depend on team size | Theory plus lake and river trials. **cited (abstract)** | No | Gives a theoretical basis for steer's sequential greedy (coverage is submodular) |
| Yu et al. 2022 (MAPPO), [arXiv:2103.01955](https://arxiv.org/abs/2103.01955), NeurIPS D&B | PPO with a centralized value function and shared parameters is a strong cooperative MARL default. It often matches or beats off-policy methods such as QMIX | Results on MPE, SMAC, Hanabi and GRF. **cited (abstract)** | [marlbenchmark/on-policy](https://github.com/marlbenchmark/on-policy) | Generic, not balloons |
| Aeronautical Journal, [Voronoi formation control of stratospheric aerostats](https://www.cambridge.org/core/journals/aeronautical-journal/article/voronoibased-distributed-formation-control-method-of-stratospheric-aerostat-for-area-coverage/CB8D4A324D4651E4297AA07E54A435A0) | Voronoi coverage plus A* formation control for 10 aerostats in real winds | Not read beyond the abstract | – | Lead only |

Precedent to take from this:
- **Planner over learner.** The only balloon-specific fleet MARL paper does not beat its geometric planner on area coverage. Our own runs show the same ranking (**measured**).
- **The algorithm form.** Industry practice (the Loon patent) and the multi-robot sensing literature both use simulate-and-search planning that improves one balloon's choice at a time. Steer is already an instance of this.
- **The gap.** No peer-reviewed study gives a fleet coverage result with seeds against a planner under forecast error. The paper can state this as an open gap (**cited** by absence, from the search above. The search was not exhaustive).

## Recommendations

### Planner: steer+ (assumed design)
1. **Same information as the learner.** Predict tracks in the shared-belief mean field, i.e. the forecast corrected by the fleet's readings with `latency_hours` applied, instead of `wind.earlier`. If that is too costly, correct the forecast only near each balloon's column.
   - This is a fairness fix, not tuning. Keep the old steer as an ablation that separates the effect of information from the effect of the algorithm.
2. **Iterated best response.** Repeat steer's pass until no balloon changes, with a cap of about 5 passes. For a fixed set of candidate schedules, every pass can only raise the planner's own objective. One pass is a special case, so steer+ can only do as well or better on the planner's objective. It is not guaranteed to do better on the true score. Precedent: Loon patent claim 4.
3. **Richer candidates.** Score two-segment schedules (level A for k hours, then level B, with k ∈ {3, 6}). This takes 7 + 6×6×2 ≈ 80 candidates per balloon. The patent describes per-hour altitude schedules. The cost is still one vmapped `_predict` call.
4. Optional: average the score over a few belief samples (mean ± sd), which makes the planner hedge against forecast error.
5. Keep the 12 h horizon and hourly replanning. Report wall-clock time per decision, as the paper's rules require.

Gradient MPC (a FOMPC-style planner for the fleet) would need a smooth coverage surrogate (soft footprints). It is the more ambitious planner and its precedent comes only from single-balloon work. Treat it as a later option, not the reference planner.

### Learner: MAPPO with drift features (assumed design)
1. **Centralized critic.** The value function reads the global state: all balloons' rows plus the coverage map coarsened to around 16×16. The actor stays decentralized and shared across balloons, as now. This is the main ingredient that Yu et al. find matters, and it attacks the credit-assignment problem directly.
2. **`features="drift"`.** Add the forecast's 6 h and 12 h displacement at each level. These are steer's main inputs. The option already exists in the code.
3. **A small tuning sweep on 2021 validation only.** Vary learning rate, network width (64 vs 256), entropy and value normalization. Disclose the budget.
4. Why not QMIX as the main learner:
   - our action is a continuous bounded climb rate, and QMIX needs a discrete action set;
   - its only balloon result did not beat the planner;
   - it needs retraining for each team size;
   - its code was not released.

A learner that could reasonably beat the planner would use the planner itself: a policy that picks among steer+'s candidate schedules, or one that learns a correction to steer+'s chosen climb rate. That is a research direction, not a baseline (**assumed**).

## Fairness and tests

- **Information:** all controllers see the same forecast and shared readings. None sees the truth. Add a test that runs the planner with a perturbed truth field and the same forecast and readings, and checks that its actions do not change.
- **Interface:** everyone emits a bounded climb rate every hour, using the same `rate()` clipping.
- **Selection:** choose planner settings (passes, k, candidate count) and learner checkpoints and hyperparameters **on 2021 only**. Score 2022 once, paired by launch. Report the learner as mean ± SD over 5 seeds and the planner with its standard error over launches.
- **Compute:** report compute per decision for the planner, and training GPU-hours plus compute per decision for the learner.
- **Reference points:** a planner run on the **true** wind (oracle steer+) gives an upper reference. It is not an admissible baseline. It shows how much of the gap comes from forecast error rather than from the algorithm.
- **Unit checks:**
  - steer+ with 1 pass and a single segment reproduces steer's decisions on fixed launches;
  - the objective never decreases across passes;
  - with N=1 the planner reduces to a single balloon maximizing its own covered area;
  - MAPPO with the critic restricted to local rows reproduces the current trainer's curve.

## Implementation gaps (code)

1. Steer plans only in a raw `WindField`. Nothing builds a belief-mean field for the planner, because the belief lives inside the JAX env (`make_env`). Fix: a gridded belief mean, or have steer+ query `_believed` along its predicted tracks.
2. `steer` makes one greedy pass and supports single-target candidates only.
3. Steer runs in a numpy loop (`fly`) outside the JAX env. To keep the information identical, steer+ should run through `make_evaluate(mission, act=...)`, the same path the learner uses.
4. `rl.policy` uses one input for both actor and critic. MAPPO needs a separate critic input (global state) and a global-state builder in `make_env`.
5. There is no Voronoi/Lloyd baseline and no QMIX. Both are optional.

## Limits of this note
- The literature search was budgeted at 15 minutes. The Haroon & Schuler paper and the Loon patent were read in full through a fetch tool, with only the patent's middle section summarized. The MAPPO, Singh et al. and Molchanov sources were checked from abstracts only. The FOMPC numbers come from `controllers.md`.
- Everything about expected gains is assumed. Ranking these methods on BalloonGym requires the runs described above.
