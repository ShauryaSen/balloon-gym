# Station keeping on four 2021 weather records

The controller trained on July winds stayed near the station about as often as the planner in August through October. Its average was higher in each window, but the differences are too uncertain to rank the two methods. This pilot checks whether a controller trained on one weather record remains competitive on other records. It does not test training on generated winds.

## Using the table

From a manuscript in `paper/`, add `\usepackage{booktabs}` to the preamble and `\input{pilot/pilot.tex}` in the text. Reference the table with `\ref{tab:station-pilot}`. Run `python paper/pilot/build.py` from the repository root with Python 3.9+ and NumPy to regenerate the table and print the intervals below.

Each row represents a 240-hour record starting at midnight UTC on the 16th. Each flight lasted 48 hours. The four records use hourly ERA5 winds on a 2° grid with 18 altitude levels. The forecast uses the previous day's wind at each location. The planner (MPC) looks ahead 12 hours, including when it has perfect information. That reference can still be beaten.

July uses new launch seeds in the same weather used to train the policies. All July flights started at hour zero. The other three records used hours 25–174. Consequently, differences between months also reflect how start times were selected. August contributed to [the eight-record fit for correcting forecasts](../../docs/error-covariance-2026-11-18.md). Both controllers with readings also use the size of the forecast error estimated from each evaluation record. Avoid calling these months untouched test data.

## How much did the learned controller gain over MPC with readings?

| Weather record | Difference in percentage points | 95% interval |
|---|---:|---:|
| July | +3.00 | [−1.12, +7.37] |
| August | +2.20 | [−3.95, +8.54] |
| September | +0.65 | [−6.06, +7.14] |
| October | +3.40 | [−1.65, +8.60] |

Within each window, draw 32 launch seeds with replacement and independently draw five training runs with replacement. Average the differences over all combinations, pairing each policy with the planner on the same launch. The intervals are the 2.5th and 97.5th percentiles of 10,000 such draws. They describe variation across launch sites and runs conditional on the chosen weather. They do not estimate uncertainty across years. The ± in the table instead describes the spread among the five trained policies.

## Data and checks

The source is Unicorn job 841948, run December 11, 2026 with BalloonGym at commit `3fa87ae`. The script checks the record and starting hour for each launch, and requires all nine results per launch. In that version, the planner and learned agent both use the same mission generator with the same random key per launch seed (`env.draw_mission_for`, `env.missions_for`, `sim.qrdqn.missions`). Both count steps ending strictly inside 50 km. The output logs record the launch seed and start time, but omit coordinates.

`flights.csv` retains the number of 3-minute steps inside 50 km out of 960. Divide by 960 to recover TWR50. Each line contains one launch and nine flights. The four references are drift, day-old forecast alone, day-old forecast with readings and perfect wind. C1–C5 are the same five July-trained [setup C policies](../../docs/qrdqn-results-2026-11-18.md) evaluated in each window. These are the December rerun scores, which differ slightly from the November sweep. Keep the two experiments separate.

To rebuild the compact data from the original rows with Unicorn access, run from the repository root

```sh
ssh -o BatchMode=yes unicorn 'cat ~/balloongym-results/rows/*/*.jsonl' | python paper/pilot/build.py --extract
```
