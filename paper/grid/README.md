# Reference grid: sources for Sections 6.3 to 6.5 and Appendix A

Every number in Tables 8 to 12 (fleet sharing, seasons, balloon physics, navigation tasks, tuned PPO by month) comes
from [table.md](table.md): the summary of the Unicorn run `runs/2026-12-15` on branch `benchmark-plan`
(commits cd3e726, 6fd7bad, bb7206f). 24,564 evaluation jobs, 41,024 flights. Launches are 32 per setting and the same
for every controller; learned rows are 5 training seeds x 32 launches.

| paper | table.md section | column |
|---|---|---|
| Table 8 (sharing) | `fleet2`, `fleet`, `fleet8`, `control`: station_keeping | TWR50 mean; "mpc" is shared belief, joint planning |
| Table 9 (seasons) | `train`, `control`, `season`, `month_2022-*`: station_keeping | TWR50 mean |
| Horizon sentence (6.2) | `control`: station_keeping | greedy (3 h horizon) vs mpc (12 h) vs mpc_truth |
| Table 10 (physics) | `control` vs `physics` | task score: relative change |
| Table 11 (navigation) | `control`: reach, max_distance, waypoints | normalized |
| Table 12 (tuned PPO by month) | `train`, `control`, `season` | normalized, ppo_tuned |

Splits: training month July 2021 (`train`), test July 2022 (`control`), season January 2022 (`season`); station
keeping on the tropical 18-level hourly records, the navigation tasks on the global 6-level 3-hourly records.
Forecast error 3.2 m/s per wind component unless stated.

PPO tuning: `runs/tune-2026-12-16` (40 random configurations x 3 tasks, trained July 2021, validated August 2021),
picked config c17, stored as `v2/ppo_tuned.json` on benchmark-plan.

Figures from the same run (not yet in the paper): [year.png](year.png) (every month of 2022),
[fleet_size.png](fleet_size.png), [balloon.png](balloon.png).
