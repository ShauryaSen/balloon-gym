# Targeted observation: which planner and learner to report (Dec 20)

Research only. No code, manuscript or experiments changed. Labels: **cited** (source checked, abstract level unless
stated), **measured** (our runs, from `paper/missions/fleet_baselines.md` and `paper/EXPERIMENTS.md`), **code**
(read in `v2/balloongym`), **assumed/proposed** (nothing shows it works yet).

## 1. The task as the code defines it (code)

- 4 balloons, 8 sites, 48 h. Each site opens 6 h in every 12 h at its own fixed phase, so 4 windows per site and 32
  slots (`mission_scores.draw_windows`). The windows are known at launch.
- A slot is credited once if any balloon is within 50 km at any 3-min sample inside the window
  (`mission_scores.slot_hits`). Credit comes from passing through. There is no service time and no
  bonus for a second visit.
- Control: each balloon chooses a climb rate every hour. Horizontal motion is set by the wind at the altitude
  reached, so travel times cannot be chosen.
- Information: a 24 h persistence forecast. The JAX env corrects it with fleet-shared readings
  (`Mission.sharing="fleet"`, latency option) through the measured kernel. `MeasuredKernel.winds(key, n, readings)`
  already samples posterior winds.

## 2. Existing baselines (measured, code)

| 2022 test, 384 launches | visit fraction |
|---|---|
| drift | 0.048 |
| steer | 0.109 |
| shared PPO, 5 seeds | 0.057 ± 0.002 (paired vs steer −0.052) |

- **Steer** (`missions.steer`) is a single sequential-greedy pass over the fleet. Each balloon picks one of 7
  constant target altitudes (stay, or 6 levels) using its 12 h predicted track. The score is new slot hits given the
  other balloons' current choices, plus a 0.01 proximity tie-break. Its limits:
  (a) it plans in the **uncorrected** forecast. `fly()` does no sensing, so steer ignores the shared readings that
  Table `tab:reference` lists as available;
  (b) the 12 h horizon sees at most the next window of each site;
  (c) it plans a single wind field with no hedging. Steer calls itself "a strong reference, not an upper bound".
- **Shared PPO**: one actor for all balloons, with per-site features (vector, open flag, time to open/close).
  Fleet2 (measured, 2021 only) found that behaviour cloning of steer into the same network and observation reached
  only 0.063–0.069, while steer flown in that environment reached 0.104. Adding forecast drift positions (6/12 h) or
  changing the action, entropy or width left PPO at about 0.065. The bottleneck is the observation and the reactive
  network, not PPO's exploration. Consequence (assumed): replacing PPO with another MARL algorithm (MAPPO, QMIX)
  without changing what the policy sees is unlikely to close the gap.

## 3. Literature: what exists and how it differs from our scoring

| Work | Demonstrated (cited) | Gap to our task |
|---|---|---|
| Team orienteering with time windows, ILS (Vansteenwegen et al. 2009, C&OR 36(12)) | fast, strong heuristic on deterministic TOPTW benchmarks | assumes vehicles choose routes and travel times. Our reachability depends on the wind |
| Stochastic TOP / TOPTW (Shen et al. 2025 survey; Panadero-style simheuristics) | simulation-plus-heuristic for random travel times | same assumption of controllable routes; few TOPTW-specific stochastic papers |
| Multiagent rollout (Bertsekas, arXiv 1910.00120) | one-agent-at-a-time rollout keeps the cost-improvement guarantee over the base policy; compute linear in agents | theory; guarantee holds in the planning model, not in the true wind |
| Distributed sequential greedy (Corah & Michael 2019; RSP 2021) | near-sequential quality for submodular multi-robot sensing | our slot-credit union is a coverage (submodular) objective, so steer is an instance of this |
| Probabilistic balloon planning (Wolf et al., ICRA 2010) | MDP over an uncertain wind field, single balloon to a goal | single vehicle, goal reaching, Titan |
| FOMPC (Pasetsky, Lin, Guo, Dean, arXiv 2511.07761; in repo `sim/planner.py`) | station keeping. Reports beating an RL baseline by 24% on TWR (abstract). The code averages cost over a batch of winds | needs a differentiable cost; slot hits are indicators |
| Loon RL (Bellemare et al., Nature 2020) and Loon fleet-planning patents | single-balloon station keeping in flight. Patents describe fleet coverage planning | no targeted-observation results; patents are not peer reviewed |
| QMIX for balloon area coverage (Haroon & Schuler, arXiv 2510.03823) | "similar" to a geometric (Voronoi) baseline on coverage | coverage only; no code link found |
| MAPPO (Yu et al., NeurIPS 2022, code `marlbenchmark/on-policy`); JaxMARL (MAPPO/IPPO in JAX, `FLAIROx/JaxMARL`) | strong on SMAC, MPE and other cooperative benchmarks with a shared actor and a centralized critic | not tested on balloons or time windows |
| Gumbel MuZero / AlphaZero search (`google-deepmind/mctx`, JAX) | policy improvement guarantee with correct values; batched JAX search | high compute; nobody has applied it to balloons |

No primary source covers fleet targeted observation with wind-driven balloons (cited search, extended terms). Any
new method here is **proposed**.

## 4. Recommended short list (proposed)

Keep drift, steer and shared PPO as reported. Add at most one planner and one learner.

**Planner: belief-sampled multiagent rollout over steer ("rollout-steer").**
- At each hour, for each balloon in turn (Bertsekas one-agent-at-a-time), try each candidate first-hour climb. After
  that hour, continue every balloon with steer (the base policy) to a 24 h horizon. Use K wind fields sampled from
  `MeasuredKernel.winds` conditioned on the **fleet-shared readings**.
- Score each option by the **expected union** of new slot credits: compute the fleet's slot hits per sample, then
  average. Averaging per-balloon expectations first and combining them is not the same. The union is what makes a
  second balloon on a risky site worth sending (hedging), and it falls out without a special term.
- Why it is the strongest defensible choice: it builds directly on steer. In the planning model (truth wind, K=1,
  continuation to the end of the episode), the rollout guarantee means it cannot do worse than steer. With sampled
  winds and a 24 h horizon, it has no guarantee and is only expected to do better. It uses existing pieces (steer, the posterior
  sampler, the JAX `_predict`). Its three gains (shared information, a longer horizon, hedging) can each be switched
  off to measure their effect.
- Cost (assumed): N·C·K·H rollouts per decision, e.g. 4×7×16×48 half-hour steps, batched in JAX. Report wall time
  per decision, as §4.2 requires.
- Backups: (i) a two-stage allocation method. Estimate the probability that each balloon reaches each slot from
  the sampled rollouts, then assign with a stochastic TOPTW heuristic (ILS). More engineering, and the assignment
  assumes allocation decisions persist. (ii) FOMPC with a soft (distance-sigmoid) slot credit. It reuses the lab's
  code but changes the objective, so its results need reporting on the hard score.

**Learner: shared-actor PPO with a centralized critic (MAPPO-style), given planner-derived per-site features and started from imitation.**
- Features per (site, candidate altitude): the predicted probability of hitting each unseen slot that is open or
  opens next, and the earliest predicted hit time, under belief samples. This is the `hit`/`pull` tensor that steer
  already computes. A set/attention encoder over sites keeps the policy independent of site order. Fleet2's drift
  features gave positions, not slot reachability, which may be why they did not help (assumed).
- Training: behaviour-clone rollout-steer (DAgger-style), then PPO fine-tune on the visit-fraction reward. Add a
  centralized critic over the joint state (MAPPO).
- The decisive pre-test is cheap: repeat fleet2's clone-steer test with the new features. If the clone does not
  approach steer (≈0.10 on 2021), the learner will not either, and the paper reports that as the open challenge.
- Not recommended: QMIX (discrete values, no balloon code, only parity shown on coverage), MuZero-style search
  (compute, and it is a planner in disguise), plain MAPPO on the current observation (fleet2 evidence).

## 5. Fairness

- Same launches, records and scorer for all controllers. Paired differences by launch.
- Same information: the planner gets forecast plus the shared readings available at decision time (same latency),
  never truth. A truth-wind run of the planner is reported separately as an **oracle headroom** row, not as a
  baseline. It also estimates how many slots can be reached at all.
- Report action-selection compute (planner samples, horizon, ms per decision) and learner training budget. If the
  learner uses planner features, it is a hybrid, and its compute per decision includes those rollouts.
- Selection on 2021 validation only (K, horizon, candidates, features, checkpoint). Score 2022 once. Record settings
  in the ledger before scoring.
- Spread: learner, 5 training seeds. Planner, seeds of the sampling RNG (≥3) plus the launch SE.
- Ablation ladder for §5's sharing question: steer(forecast) → steer(belief mean, own readings) → steer(belief mean,
  fleet readings) → rollout(K samples, fleet). This keeps information effects apart from search effects.

## 6. Tests to write before any run

1. Rollout with K=1, truth wind, the continuation running to the end of the episode, and the base policy being
   steer exactly as it flies (planning in the forecast) never scores below steer, launch by launch, on a set of 2021
   launches. A truncated horizon or sampled winds break the guarantee, so those settings are tested only on average.
2. The planner's internal slot credit equals `mission_scores.slot_hits` on the same track (scorer parity).
3. The planner gets no truth: extend `tests/test_information.py`'s leak test.
4. A slot already seen gives zero gain, and two balloons on one slot count once.
5. Results are deterministic for a fixed seed. Turning sharing to "own"/"none" changes the readings the sampler
   conditions on.

## 7. Implementation gaps (code)

- `missions.fly` (numpy loop, used for steer) does no sensing. Readings exist only in the JAX `make_env`. The
  planner needs either the env's readings passed to it or the planner wrapped as a `policy_rates` function inside
  `make_evaluate`.
- `steer` takes a single `field`. It needs a batch axis over K winds (`_predict` vmaps easily) and a vectorized
  per-sample union credit.
- The horizon is capped at 12 h with constant-altitude candidates. Rollout needs a 24 h base-policy continuation
  that re-plans steer inside the rollout, or a cheaper fixed continuation (choose one and document it).
- The posterior sampler is tested for station keeping. Check its fleet use (several balloons' readings, latency).
- The learner's features add the planner's cost to every env step during training. Budget them on GPU before
  committing.

## Decisions for the main thread

1. Add new methods to §5, or keep steer/PPO and present rollout-steer only as an open-challenge direction?
2. Whether the oracle-wind row belongs in the paper.
3. Learner scope: run only the clone pre-test first (recommended), or the full MAPPO run.

## Sources

- Vansteenwegen et al. 2009, ILS for TOPTW: https://researchr.org/publication/VansteenwegenSBO09-0
- Orienteering survey (Shen et al. 2025): https://arxiv.org/abs/2512.16865
- Stochastic TOP simheuristic: https://riunet.upv.es/bitstream/10251/201517/1/
- Bertsekas, Multiagent rollout: https://arxiv.org/abs/1910.00120
- Corah & Michael, distributed submodular planning: https://ri.cmu.edu/publications/distributed-matroid-constrained-submodular-maximization-for-multi-robot-exploration-theory-and-practice ; RSP: https://arxiv.org/abs/2107.08550
- Wolf et al. 2010: https://ntrs.nasa.gov/citations/20120006652
- FOMPC: https://arxiv.org/abs/2511.07761
- Haroon & Schuler 2025: https://arxiv.org/abs/2510.03823
- MAPPO: https://arxiv.org/abs/2103.01955 , https://github.com/marlbenchmark/on-policy
- JaxMARL: https://arxiv.org/abs/2311.10090 , https://github.com/FLAIROx/JaxMARL
- mctx: https://github.com/google-deepmind/mctx
- Kartal et al. 2016, MCTS task allocation with time windows: https://ojs.aaai.org/index.php/AAAI/article/view/9945
- Loon fleet-planning patents (not peer reviewed): https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9014957
