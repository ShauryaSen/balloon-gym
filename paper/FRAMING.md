# BalloonGym paper framing

Source of truth for the text: [main.tex](main.tex) ([PDF](outline.pdf)). This page records the framing behind it and what each claim rests on. Updated Dec 19, 2026.

> We introduce BalloonGym, a fast and configurable benchmark for developing and evaluating stratospheric balloon control algorithms across multiple real-world-inspired missions and atmospheric conditions.

**Title.** BalloonGym: A Fast, Configurable Benchmark for Stratospheric Balloon Control.

**One-line story.** Balloon control is the research domain. BalloonGym is the contribution. Atmospheric fidelity is an example of the research it enables.

## Three design principles

- **Configurability.** Researchers can customize missions, balloon dynamics, atmospheric conditions, fleet configurations and available information.
- **Computational Efficiency.** Parallelized simulation enables large-scale reinforcement learning experiments.
- **Standardized Evaluation.** Shared evaluation scenarios, metrics and baselines enable consistent comparisons across algorithms.

## Paper structure

1. **Introduction.** Balloons navigate horizontally by changing altitude. The problem combines indirect control, long-horizon planning, partial observability, environmental uncertainty and multi-agent coordination. Existing infrastructure (BLE, RL-HAB) supports parts of it. Introduce BalloonGym and the three principles.
2. **Related work.** Balloon control (Loon RL, first-order MPC, coverage, coordinated observation). Balloon simulators (BLE, RL-HAB). RL benchmarks (Building2Building as the design reference).
3. **The BalloonGym suite.** Dynamics, atmosphere (true wind separate from forecast), the three missions, and the configurability table:

   | Configurable component | Relevant RL research | Example research question |
   | --- | --- | --- |
   | Mission | Long-horizon planning | How should agents prioritize time-sensitive objectives? |
   | Balloon and fleet | Multi-agent RL | How can balloons coordinate to maximize collective coverage? |
   | Environment | Generalization | How does atmospheric diversity affect policy robustness? |
   | Information | Partial observability | How should agents balance forecasts against local observations? |
   | Controller | Model-based RL | When does planning outperform learned control? |

4. **Computational efficiency and standardized evaluation.** JAX, 128 parallel balloons, median 59.8 min for 40M transitions on one RTX 6000 Ada ([speed](benchmark/speed.md)). Reference configurations, 384 test launches (2022), 128 validation launches (2021).
5. **Baselines and open challenges.** Drift, planning or heuristic, RL (QR-DQN station, PPO fleet).

   | Mission | Drift | Planning or heuristic | RL (5 seeds) |
   | --- | ---: | ---: | ---: |
   | Station keeping | 5.7 | 23.1 | **25.3 ± 0.5** |
   | Fleet area coverage | 6.9 | **11.5** | 9.3 ± 0.5 |
   | Targeted observation | 4.8 | **10.9** | 5.7 ± 0.2 |

   Sources: [station](sources/v2_test.md), [fleet](missions/fleet_baselines.md). Learned control wins station keeping. Fleet missions are open challenges.
6. **Research enabled by BalloonGym.** Two exploratory studies, presented as such.
   - Wind layers in training: 2 / 6 / 18 layers → 6.66 / 10.02 / 10.87 h within 50 km; six layers recover about 80% of the gain ([annual](annual/README.md)).
   - Forecast error: planner 19.9 / 15.6 / 13.4 / 11.7 h vs learned 15.3 / 14.9 / 14.1 / 14.0 h at 1.0 / 3.2 / 5.0 / 5.7 m/s ([forecast_error](fidelity/forecast_error.md)).
7. **Discussion.** Research opportunities (planning + learning, fleet as sensing network, energy constraints) and limitations (historical reanalysis is not real flight, simplified tasks, few baselines).
8. **Conclusion.**

**Figures.** (1) Overview: three missions, configurable components, common evaluation. (2) Balloon navigation intuition: wind profile and an altitude change that reverses direction. (3) Computational efficiency: throughput vs batch size. (4) The two Section 6 studies.

## Claims that need care before submission

- **Ranking reversal (§6.2).** At 5.0 m/s the planner's 95% interval is 11.5–15.3 h, so 13.4 vs 14.1 is within noise. Only 5.7 m/s (11.7 vs 14.0) is clear. The learned checkpoint was selected on these same 128 launches.
- **Not yet implemented** (see [CONFIGURATIONS.md](CONFIGURATIONS.md)): one unified config interface, explicit launch place/time, fleet start positions other than a ring, communication settings for the fleet missions, powered balloon for fleet training, an energy-aware objective. Section 3 sentences that rely on these need the feature or softer wording.
- **Figure 3 comparison with other environments** needs a BLE/RL-HAB throughput measurement we have not run.
- Historical weather (ERA5) is not real flight. Do not select training settings on 2022 results.

## Appendix material (not in the main story)

[All fidelity conditions](fidelity/README.md), [matched generator comparison](sources/matched.md), [global sources](sources/v2_test.md), [additional years](sources/years.md), [second learner](sources/ppo.md), [BLE comparisons](benchmark/ble_real.md), [powered-balloon training](benchmark/into_ble.md), [physics](benchmark/physics.md), [wind checks against Loon flights](flights/README.md), [boundary resets](DURATION.md), [target distance](missions/distance_runs.md). cBottle is one optional weather source; the paper does not depend on it.
