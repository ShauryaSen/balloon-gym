# Section 5 baseline decisions and implementation gaps

20 December 2026. Research planning only. The [current paper](../main.tex) and [fleet3 results](../missions/fleet_baselines.md) are separate from proposed additions.

| Controller | Area coverage | Targeted observation | Evidence status |
|---|---:|---:|---|
| Hold altitude | 6.9% | 4.8% | Measured reference for the value of steering |
| Hourly steering with 12 h lookahead | 11.5% | 10.9% | Measured, uses the uncorrected day-old wind |
| Shared-policy PPO | 9.3 ± 0.5% | 5.7 ± 0.2% | Measured, mean and sample SD across five training runs |

## Recommended additions, pending implementation and evaluation

| Mission | Planner | Learner |
|---|---|---|
| [Area coverage](coverage-baselines.md) | Use shared readings to correct the forecast, consider two successive altitude choices, and revisit each balloon’s plan after the others choose. Score the union of footprints at each time. | One policy shared across balloons with a fleet-wide value estimate during training (MAPPO). Try predicted 6 h and 12 h displacement as extra inputs. |
| [Targeted observation](observation-baselines.md) | Try each first-hour climb, then simulate the fleet following the greedy rule over 24 h under several plausible winds. Maximize the average number of distinct new site-window hits. | Same MAPPO core. Test whether predicted arrival times and chances of reaching each open site help imitate the greedy controller on 2021 before adding planner demonstrations. |

The planners are proposed adaptations. No claim of superiority or guarantee under uncertain winds. A perfect-wind run is a diagnostic only. Keep a comparison with the original inputs to separate changes to the learning algorithm from richer features. Count planning and demonstration costs.

## What the current results establish

The greedy planner scored 11.5% area coverage against 9.3% for shared PPO. The planner used the raw forecast, while PPO used a forecast corrected with shared readings. The existing comparison measures the two complete controllers. It cannot isolate the effect of planning, learning or measurement sharing. PPO used default settings.

For the first coverage comparison, keep the seven altitude choices and one planning pass fixed. Change only whether the planner uses shared readings. Then test repeated passes and two-stage plans separately. For the learning comparison, hold policy inputs fixed while adding the fleet-wide value network. Test richer inputs separately. Select variants on 2021 validation.

## Verification still needed

- Coverage planner and learner. Compare the time-average area covered by at least one balloon. A result for spacing, staying within the region or total area ever visited cannot establish this score.
- Observation planner and learner. Count each of the 32 site-window pairs at most once. Repeated visits and distance travelled are different objectives.
- Verify the fleet3 training snapshot before calling a new method MAPPO. The current [trainer](../../v2/balloongym/train.py) calls the existing learner MAPPO with parameter sharing. Its [policy](../../v2/balloongym/sim/rl.py) feeds the same observation to the action and value networks. Document what each network can see and what a proposed alternative changes.
- Check each controller's use of shared readings against Table 3. Permission to use measurements does not imply that the controller uses them.

## Before adding a proposed result

Record the source, differences from the published method, implementation and test status, information access, training and planning budgets, and evidence file. Select settings on 2021 only. Compare frozen controllers on identical 2022 launches with the same action limits, mission scores and observations available. Report custom conditions separately. Do not import scores measured in another environment.

## Additional evaluations for Section 5

- Run the same fleet planner with perfect future winds on each fleet task as a separate diagnostic. This measures the effect of forecast information for that planner. It cannot certify which sites are reachable or the optimal mission score.
- Perciatelli44 still needs the station-keeping reference evaluation. Scores from inside BLE use different launch and physics settings.
- The station PPO evaluation repeats each action for ten three-minute steps. The benchmark permits action repetition. Preserve this disclosure when comparing against QR-DQN.
