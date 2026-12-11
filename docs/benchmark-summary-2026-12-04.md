# balloongym: a benchmark for controlling stratospheric balloons in real wind with a wrong forecast

Draft, 2026-12-04. The environments, reference controllers, learning baselines and evaluation pipeline are
built and tested. No result on real wind exists yet, so the results section describes what will be measured
rather than what was found.

## Abstract

A superpressure balloon has no propulsion. It moves by changing altitude to find a layer of wind blowing the
way it wants to go, which makes controlling one a planning problem over a wind field the controller only knows
through a forecast, and forecasts of stratospheric wind are often wrong by several metres per second.
Reinforcement learning has been applied to this problem before, but policies have been trained and scored in
the same simulated wind, which leaves open whether they would work in real weather with a realistically bad
forecast. We present balloongym, a benchmark in which the true wind is ERA5 reanalysis from dates that training
never sees, and the forecast the controller receives carries an error matched to that of a real day-old
forecast. It has four tasks (staying near a point, reaching a goal, travelling as far as possible, and visiting
a chain of waypoints), each for one balloon or a fleet of four, exposed through the standard Gymnasium interface
and as vectorised JAX environments. Every controller is scored against non-learned references that run in the
same simulator, from a balloon that never changes altitude up to model predictive control (MPC) and a planner
that sees the true wind, and scores are normalised so that 0 is the drifting balloon and 1 is MPC. Four
benchmark settings each change one thing between training and testing: the year, the season, the size of the
forecast error, and the number of balloons.

## 1. Introduction

The difficulty of balloon navigation comes almost entirely from the wind. A balloon can move up and down within
a band of the stratosphere, roughly 14 to 20 km, but horizontally it goes wherever the wind at its altitude
carries it. Because wind direction often changes with altitude, a balloon can still steer by choosing which
layer to sit in, and a good controller has to know, or guess well, what the wind is doing at each level along
its path. What it actually has is a forecast that can be several metres per second off, plus the wind it
measures where it is.

The best-known learned controller for this problem was trained by Loon, Google's project to provide internet
access from balloons, which used reinforcement learning to keep balloons near a fixed point and flew it over
the Pacific (Bellemare et al., 2020). Its training environment was later released as the Balloon Learning
Environment (BLE; Greaves et al., 2021), which remains the standard benchmark. In BLE, wind is sampled from a
generative model trained on reanalysis data, the forecast is that wind plus a smooth random perturbation, and
the agent is both trained and scored in this simulated setting. This is a reasonable way to train, but it means
the benchmark cannot tell us whether a policy would hold up when the wind is real and the forecast is as wrong as
real forecasts are.

A preliminary experiment suggests the gap can be large. We flew an MPC controller, which replans its altitudes
against the forecast every few hours, under forecast errors of different shapes and sizes, and measured what
fraction of the improvement over a drifting balloon it gives up compared with flying on a perfect forecast. With
an error about the size of BLE's perturbation it gave up between 9 and 20 percent. With an error the size of a
real day-old forecast's, about five times larger, it gave up between 73 and 79 percent. The shape of the error
made no difference we could detect over 32 launches, while its size made a large one. A benchmark that only shows
controllers the smaller error is therefore likely to overstate how well they do.

balloongym is built to make this question measurable. Its contributions are:

- environments for four balloon tasks, for one balloon or a fleet, in which the truth is real ERA5 wind and the
  forecast's error is fitted to that of real day-old forecasts, behind the Gymnasium interface and as
  vectorised JAX environments that step thousands of balloons in one call;
- held-out wind, with training, test and opposite-season months kept separate, and each test launch starting at
  its own time within its month, so a score averages over many weather situations rather than one;
- a ladder of reference controllers that run in the same simulator as the learned agents, and a normalised score
  built on them;
- four settings that each isolate one source of shift between training and testing.

## 2. Simulation

**Dynamics.** The balloon is modelled kinematically. Its horizontal velocity is the true wind at its position,
altitude and time, interpolated from the wind data, and the controller chooses a change of altitude each step,
up to a fixed climb rate. We do not model power, battery or the day and night cycle, which BLE does; the
benchmark is about navigating with uncertain wind, and these are left out of scope.

**Wind.** The true wind is ERA5, the European Centre for Medium-Range Weather Forecasts' hourly reconstruction of
past global weather (Hersbach et al., 2020), taken at the 18 of its native vertical levels that lie between 14.3 and 20.2 km. Station
keeping uses a tropical region (30S to 30N, every level, hourly) and the other tasks a near-global one (80S to
80N, every third level, every 3 hours), both on a 2 degree grid. Each month of data also includes the day
before it, so that a forecast made from the previous day's wind is available from the first hour.

**Forecast.** The controller never sees the true wind. For the travel tasks its forecast is the true wind plus
an error that varies smoothly in space and time, drawn from a Gaussian process whose correlation lengths (544 km
horizontally, 1.3 km vertically, 9.1 hours in time) and default size (3.2 m/s) were fitted to the error of real
day-old forecasts against ERA5. For station keeping the forecast is persistence, the wind at the same place
exactly a day earlier, which is a crude but real forecast with a real error, and the controller's estimate of
that error uses correlations measured from the data in the same way.

**Belief.** Each balloon measures the wind where it is, and the controller's estimate of the wind (its belief)
is the forecast corrected by these measurements, computed as the Gaussian process posterior given every reading
taken so far. In a fleet, all balloons share their readings. A single reading mainly corrects the wind near the
balloon's own altitude, since the error decorrelates over about a kilometre vertically, which limits how much a
balloon can learn about the layers it is not in.

**Planner.** The MPC reference optimises a sequence of altitude changes over a fixed horizon (60 hours for the
travel tasks, 12 hours for station keeping) to minimise the task's cost under the current belief, executes the
first step, and replans as new readings arrive. The same planner, given the true wind instead of the belief,
provides the upper references described in section 5.

## 3. Tasks

| environment | goal | step | action | episode | value reported |
|---|---|---|---|---|---|
| StationKeeping-v0 | stay within 50 km of a point | 3 min | up, stay or down | 2 days | fraction of time within 50 km |
| Reach-v0 | reach a point 2,000 km downwind | 3 h | climb in [-1, 1] of the cap | 6.25 days | distance to goal, summed over steps |
| MaxDistance-v0 | travel as far as possible from launch | 3 h | same | 6.25 days | distance from launch |
| Waypoints-v0 | visit three points in order | 3 h | same | 6.25 days | distance to next point, summed |

Station keeping follows the formulation used by Loon and BLE so that results can be compared with that line of
work. Launches are near the equator, where winds at different altitudes often blow in opposite directions and
holding position is feasible. The observation is BLE's: the balloon's distance and bearing to the station, and
for each altitude, the believed wind there and how uncertain it is. The reward is also BLE's, 1 inside the 50 km
radius and decaying with distance outside it.

The other three tasks launch at mid-latitudes, where the winds are stronger and more uniform and the useful
question is how far and where a balloon can go. Their observation gives each balloon its position relative to
its goal and the believed wind at each altitude around it. The reward is the negative distance cost of each
step, so the return is exactly the negative of the cost the MPC planner minimises. Reach and waypoints end once
every balloon has arrived or every point has been visited, and the other two tasks run to their time limit.

Each task also has a fleet version in which four balloons share one reward and one belief. For the travel tasks
the cost is summed over the fleet. For station keeping the station counts as held while any balloon is within
50 km, so the fleet's problem becomes one of coverage, in which balloons can take turns. Each balloon's
observation adds the distance of the nearest other balloon to the station and whether some other balloon is
already holding it.

All tasks take a time step option, so the four can be run at one control rate (any step between 30 and 60
minutes works for all of them). Changing the step changes only how often the controller acts: the episode
length, climb rate, planner horizon, how often wind is measured, and the learning agents' discount are all kept
fixed in hours.

## 4. Interface

Every task and its fleet version are registered with Gymnasium:

```python
import gymnasium as gym
import balloongym

env = gym.make("BalloonGym/Reach-v0", wind="test")
envs = gym.make_vec("BalloonGym/Reach-v0", num_envs=256, vectorization_mode="vector_entry_point", wind="train")
```

The `wind` argument names a split (`train`, `test` or `season`). Underneath the Gymnasium wrapper is a pure JAX
implementation of `reset` and `step` that can be compiled and vectorised, and the vector environment uses it to
step the whole batch in a single call, with Gymnasium's standard automatic reset. A small synthetic wind field
is included for tests and for getting started without downloading any data, though no result should be
reported on it.

## 5. Reference controllers and the score

Results in this domain are hard to read without points of comparison, and here good non-learned controllers
exist. balloongym flies every controller, learned or not, through the same simulator with the same random draws
for launch, forecast error and flight, so two controllers on the same launch face the same weather and the same
forecast.

| controller | what it does |
|---|---|
| coast | never changes altitude |
| greedy | MPC with a 3 hour horizon |
| fixed plan | plans once on the initial forecast and follows that plan (travel tasks) |
| MPC | replans on the current belief, every 3 hours (travel tasks) or 72 minutes (station keeping) |
| MPC, no readings | MPC whose belief ignores the balloon's measurements |
| MPC, true wind | MPC given the true wind in place of the forecast |
| hindsight | replans the whole remaining flight on the true wind at every step (travel tasks) |

The normalised score is

    score = (agent − coast) / (MPC − coast),

computed from means over the test launches. A score of 0 means no better than drifting, 1 means as good as MPC,
and above 1 means better than MPC. MPC on the true wind and hindsight are reported as ceilings on what any
controller could reach. We use coast as the floor rather than the fixed plan because on station keeping the
fixed plan was no better than coasting in our tests, and we take the ratio of means rather than averaging a
per-launch ratio because some launches leave little room between coast and MPC, which makes their ratio
unstable. Each result is reported as the mean, the interquartile mean and a 95% bootstrap interval over 32 test
launches, following the recommendations of Agarwal et al. (2021).

The learned baselines are PPO (Schulman et al., 2017) for the travel tasks and QR-DQN (Dabney et al., 2018), the
algorithm Loon and BLE used, for station keeping. Each is trained with five random seeds on launches that never
overlap the test launches, and QR-DQN keeps the weights that score best on a separate set of validation
launches, so the test launches are used for nothing but the final score.

## 6. Benchmark settings

Each setting changes one thing between training and testing and holds everything else fixed.

| setting | trained on | tested on | question |
|---|---|---|---|
| control | July 2021 | July 2022 | does a policy work in weather it has not seen, in the same season? |
| season | July 2021 | January 2022 | does it work in the opposite season? |
| forecast shift | July 2021, forecast error 0.64 m/s | July 2022, error 3.2 m/s | does a policy trained with an easy forecast hold up with a realistic one? |
| fleet | July 2021, four balloons | July 2022, four balloons | can a shared policy make use of several balloons? |

The forecast-shift setting is the most direct test of the motivation in section 1. An error of 0.64 m/s is a
fifth of a day-old forecast's, roughly the forecast quality implied by BLE's perturbation, so a policy trained
at that size and tested at 3.2 m/s stands in for one trained in an optimistic simulator and deployed with a real
forecast.

Every test launch starts at a time drawn at random from within its month, fixed by the launch's seed, so a
controller is scored across the range of weather the month contains rather than on a single situation.

## 7. Evaluation at scale

The full benchmark is a fixed list of jobs: every reference controller on every test launch, five training runs
per learned baseline, and one evaluation of each trained policy, 2,148 jobs in all. They run as independent
jobs on a compute cluster, each writing its own results, so a failure costs one result and can be rerun alone.
The ERA5 data for the three months is downloaded from a public archive with a single command and needs no
account. An MPC flight takes 10 to 20 seconds on one CPU, which is why the references are run on a cluster
rather than a single machine.

## 8. Results so far

There are no results on ERA5 yet. The only numbers so far come from the synthetic field with four launches, and
they show that the scoring orders the references as expected, with coast worst and hindsight best on every task:

| task | coast | MPC | hindsight |
|---|---|---|---|
| station keeping, fraction within 50 km | 0.05 | 0.17 | n/a |
| reach, summed km to goal | 126,702 | 45,270 | 33,866 |
| max distance, final km from launch | 2,297 | 4,857 | 5,468 |
| waypoints, summed km to next point | 267,796 | 63,864 | 47,271 |

These are not benchmark results, since the synthetic field is not a model of real weather, but they confirm the
pipeline works end to end.

## 9. Limitations and future work

The learned baselines are currently the weakest part of the benchmark. PPO runs with default, untuned settings
and does not yet make good use of the forecast, and QR-DQN has only been trained briefly. A benchmark can report
that learning falls short of MPC, but only after the learning agents have had a fair chance, so both need tuning
before the main results can be read. Fleet station keeping also has no learned baseline yet.

Two further settings are planned. Wind transfer would train on generated wind, from a learned generative model of
wind fields like BLE's, and test on ERA5, which is the most direct form of the question this benchmark asks.
Region transfer would train in the tropics and test at mid-latitudes.

The dynamics are kinematic, with no model of power or of the day and night cycle. The forecast error for the
travel tasks is a statistical model rather than an archive of real forecasts, although its size and correlation
lengths are fitted to real forecast error. Before release, the ERA5 data needs a public host and a check of its
licence terms for redistribution, and the trained policies need to be published alongside the code.

## References

Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., and Bellemare, M. G. (2021). Deep reinforcement
learning at the edge of the statistical precipice. NeurIPS.

Bellemare, M. G., Candido, S., Castro, P. S., Gong, J., Machado, M. C., Moitra, S., Ponda, S. S., and Wang, Z.
(2020). Autonomous navigation of stratospheric balloons using reinforcement learning. Nature.

Dabney, W., Rowland, M., Bellemare, M. G., and Munos, R. (2018). Distributional reinforcement learning with
quantile regression. AAAI.

Greaves, J., Candido, S., Dumoulin, V., Goroshin, R., Ponda, S. S., Bellemare, M. G., and Castro, P. S. (2021).
Balloon Learning Environment. https://github.com/google/balloon-learning-environment

Hersbach, H., et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). Proximal policy optimization
algorithms. arXiv:1707.06347.
