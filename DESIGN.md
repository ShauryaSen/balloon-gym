# balloon-sim design

Every piece of code here exists because a decision below needs it. Decisions are locked by Shaurya and Rohan.

## The experiment

How well can a balloon controller do as the wind forecast gets worse, compared to what any controller could do?

## Locked decisions

1. **Task: a single leg.** Fixed start, fixed goal, 80 steps of 3 h. Cost $J = \sum_{k=1}^{80} \lVert x_k - \text{goal} \rVert$.
   The same start, goal and true wind for every controller and noise level within a seed.
2. **Outputs.** Every run records both metrics: summed distance and final distance to the goal. For each MPC
   horizon, two figures of the same form (one per metric) against noise σ, with lines for hindsight, best fixed
   plan and MPC at several n_winds, plus the normalised score. Hindsight and fixed plan always plan the full
   80 steps, so their lines are shared across horizon figures. The cost the planners optimise is a parameter
   (summed or final); the bounds are guaranteed only for the metric that was optimised.
3. **Belief.** Behind an interface. Version 1 is fixed: the GP prior with the forecast as mean, never updated.
   An updating belief (readings at the balloon) comes later and must slot in without changing controllers.
4. **Wind.** One record format: true wind and coordinates on a (time, level, lat, lon) grid. Version 1 uses the
   ERA5 wide North Pacific record. cBottle comes later through the same format.
5. **Noise.** Forecast $F = W - e$ with $e$ drawn from the belief's own kernel at scale σ. The truth $W$ never
   changes with σ, and the belief is calibrated by construction.
6. **Position: latitude and longitude in degrees**, longitude 0 to 360. No projection: both the ERA5 and the
   converted cBottle records are regular lat/lon grids. Grid spacing, box and time step are read from the file,
   never hard-coded (ERA5 wide: 2 deg, 3 h; cBottle: 1 deg, 6 h). One step moves
   $\Delta\text{lat} = v\,\Delta t / R$ and $\Delta\text{lon} = u\,\Delta t / (R \cos \text{lat})$, in radians.
   Distance in the cost is great-circle distance in km.
7. **Altitude in km.**
8. **Action: climb rate in km per step**, capped.
9. **Integration: one Euler step per 3 h move**, with the number of substeps as a parameter.
10. **One planner, three controllers.** The planner takes a state, a batch of winds and a horizon, and returns an
    action sequence. Hindsight plans once on the true wind. Fixed plan plans once on belief draws. MPC replans
    every step on belief draws.
11. **Planner: Myles's FOMPC recipe** (random candidates, previous plan, coast; best refined by normalised
    gradient descent), every number a parameter. The refinement optimiser is selectable: L-BFGS (the
    default, after it found much better hindsight plans on ERA5) or Myles's normalised gradient descent.

12. **Belief draws by random Fourier features**, as in zermelo: a product kernel whose factors each draw their
    own frequencies. Horizontal distance is measured on the unit sphere in 3D, so the same code works for a
    global cBottle field. The forecast noise is drawn by the same sampler, so belief and noise share a kernel.
    Chosen because it extends to an updating belief (pathwise conditioning) and is the published method.
13. **Every wind is a grid field.** Truth, forecast and each belief draw are the same type: an array on the
    record's grid plus one interpolation function. The planner never knows which it is flying.
14. **Environment: uv.**
15. **Running experiments: three scripts.** `run_cell.py` runs one (seed, σ, controller, horizon, n_winds) and
    writes one row; `submit.py` lists cells and submits a Slurm array; `plot.py` reads rows and draws figures.
16. **Layout: one file per idea.**

    ```
    balloon_sim/
      wind.py         grid record, loading, interpolation
      dynamics.py     one step, a rollout, the costs
      belief.py       Belief interface, the fixed GP prior, drawing winds
      planner.py      Myles's recipe
      controllers.py  hindsight, fixed plan, MPC
      episode.py      fly one controller in the true wind, return trajectory and metrics
      task.py         where an episode starts and where its goal is
      results.py      the result row: its columns, writing and reading
      cells.py        which flights a sweep is made of, and the keys a flight is drawn from
      config.py       one frozen dataclass per piece
    scripts/          run_cell.py, submit.py, plot.py, fit_kernel.py, convert_cbottle.py
    tests/
    ```

17. **Types and tests.** Plain type hints, shape comments only where shapes are not obvious. Tests check physics
    and math: gradient vs finite differences, still air, belief draws match the kernel's variance, and the three
    controllers ordered correctly on a toy wind.
18. **Start and goal.** Two modes: drawn per seed (start inside the box with a margin, goal at distance D in a
    random direction, redrawn if outside) or fixed coordinates. D defaults to 1,000 km. The noise draw is
    per seed in both modes.
19. **Edges.** Altitude is held inside the record's levels by the step itself, so the planner and the simulator agree
    on it exactly; at the floor or ceiling a climb past it has no gradient. Position is held to the box by the
    simulator only, so the planner's gradient never dies at the box's edge. (Changed after the first ERA5 run,
    where an unclipped planner dived to 11 km under a 14.8 km floor and its plans stopped matching the flights.)
20. **Start altitude** at the middle of the range; **climb cap** 1.1 km per step.
21. **Configuration.** One `config.py` of frozen dataclasses, one per piece (wind, balloon, task, noise and belief,
    planner, experiment), defaults in code, overridden from the command line. Every result row stores the full
    config it ran with. No YAML, no Hydra.
22. **JAX**, limited to `jnp`, `grad`, `vmap`, `jit`, and `lax.scan` in the rollout only. Every function pure, so
    many seeds can later be flown at once on one GPU.

23. **Kernel fitted to data.** `scripts/fit_kernel.py` fits the lengthscales and amplitude to a record's forecast
    error (truth minus forecast). The fitted numbers become the config defaults for that record.
24. **Build order.** wind, dynamics, planner, hindsight end to end, belief with fixed plan and MPC, scripts. Each
    step tested before the next.

25. **The belief learns before the sweep runs.** At each move the balloon reads the wind where it is and the belief
    conditions on it (pathwise update of the random Fourier draws), so MPC plans on what it has learned. Hindsight
    and the fixed plan do not learn: one knows the truth, the other never looks. A reading is the true wind at
    the balloon's own point, exactly, as zermelo's default readout; the belief assumes a 0.01 m/s jitter on it,
    which is what zermelo does and is numerical, not a modelled error.
26. **Kernel fitted to the record's stale forecast** (truth minus the truth 24 h earlier) as the headline: errors
    shaped like a day-old forecast's. On the ERA5 wide record that gives 544 km, 1.18 km in altitude, 9.4 h,
    2.79 m/s, against 1,013 km, 3.54 km, 58 h when fitted to the wind itself. A stale forecast can be built from any
    time series (`fit_kernel.py --stale-hours 24`), and on `cbottle_jul_s100` it gives 578 km, 4.4 km, 9.9 h,
    5.9 m/s: the config's defaults. The sweep's noise levels are multiples of that fitted sigma, so the ladder
    means the same thing on any record.
27. **Both metrics plotted**, summed and final distance; which one leads is Sarah's call.
28. **cBottle is the wind source**, global, so there is no box edge (Sarah's call to use cBottle). The released
    cBottle-video rollouts (four on Unicorn, 14 days at 6 h), converted by `scripts/convert_cbottle.py` to a 2
    degree global grid between 80S and 80N at the 200 and 50 hPa levels (11.8 and 20.6 km), the two levels it
    offers in the balloon band; the balloon is confined between them. Longitude wraps at 360 (the record carries
    its first column again at 360 so the blend crosses the seam); starts and goals stay within 60 degrees of the
    equator. Shaurya's retrained 18-level generator replaces it once time-stitching exists.
29. **Six-hour moves**, the cBottle frame: the climb cap is 2.2 km per move (1.1 km per 3 h) and an episode is
    50 moves, 12.5 days of a 14-day rollout.

30. **The sweep's grid, chosen so it need not be rerun.** Noise: 0, 0.25, 0.5, 1, 2 and 4 times the fitted
    day-old error. MPC horizons 5, 10, 20 and 50 moves: a doubling ladder up to the whole episode, where MPC
    shares the bounds' horizon. MPC draws 0, 1, 4, 16 (the mean, one sample, two doublings to show
    saturation); fixed-plan draws the same plus 64, its best proxy-bound estimate. 32 seeds, which can be
    extended later since seeds are independent and paired; the other axes cannot be changed without rerunning.
31. **Only the moves left in the episode count in a plan.** MPC near the end would otherwise optimise moves
    it never flies, in wind frozen at the record's last frame, more so the longer the horizon.

32. **Wind: a global ERA5 record at the balloon's six levels** (`era5_global_jul2021.npz`: 2021-07-16 for
    240 h at 3 h, 2 degrees, 80S to 80N, 14.8 to 20.2 km), built by `balloon-env-dev/unicorn/make_zermelo_record.py`
    with a global box. Replaces released cBottle after one sweep: with only 11.8 and 20.6 km in the band,
    both at jet speeds, no controller could hold position and the experiment measured drift; every cBottle
    number is in `docs/cbottle-2026-10-21.md`. Global, so there is still no box edge. cBottle returns through
    Shaurya's retrained 18-level generator once time-stitching exists. Moves are back to 3 h with a 1.1 km cap;
    an episode is still 50 moves.
33. **Launches in the summer mid-latitudes, 20N to 50N**, the goal 300 km downwind. Where the balloon
    launches decides whether any controller can hold: a seed in the southern winter jet (35 m/s at every level)
    drifts 7,000 km under hindsight. The band matches the North Pacific record the lab already used, and the
    kernel is fitted within it (3.2 m/s, 544 km, 1.3 km, 9.1 h).
34. **Hindsight replans on the truth** (replacing the one plan flown blind), and **refinement keeps the best
    iterate**: one solve from a random pool left MPC on a perfect forecast beating hindsight by a tenth, and
    L-BFGS's line search could wander uphill and hand back a worse plan than it started from. Both found by the
    first sweep. L-BFGS beat Myles's normalised descent on 7 of 8 ERA5 seeds and random search on all 8, so the
    optimiser is not what limits the controllers.

35. **Goal 1,000 km downwind**, replacing 300 km, chosen by a rule fixed before the test
    (`docs/goal-distance-test-2026-10-22.md`): the longest distance at or above 1,000 km where hindsight comes
    within 200 km on at least 24 of 32 seeds. 1,000 km: 27/32; 2,000 km: 21; 3,000 km: 14. Every row now also
    records closest approach and when it happened, since final distance misreads a far goal.

36. **Hindsight is the best search found on the true wind**, per seed and per metric: the minimum over
    hindsight's own flight and every zero-noise cell, all of which plan on the truth. On the 1,000 km sweep the
    zero-noise MPC at horizon 20 was below hindsight on average (-34 km, within noise) but by up to 1,593 km on
    single seeds, where hindsight's 50-move search went badly. The ceiling should not depend on one search's
    luck. Applied when results are read (`results.best_hindsight`), so no rerun.

37. **The episode ends on arrival.** The first time the balloon is within `task.arrival_km` (200 km, the radius
    the goal-distance rule was fixed with) the episode is over, and the moves after it cost nothing. The old
    objective summed distance over all 50 moves with no terminal cost, so the last moves carried almost no
    weight and the best plan threw the end of the episode away: every controller reached the goal around move
    26 and was then blown a thousand km off it, hindsight included. The rule makes the task reach the goal,
    and reach it soon. `arrival_km = 0` turns it off and gives back the old sum exactly, so the sweeps before
    this one are still readable. Both the planner and the simulator apply it, or the planner would be
    optimising something it is not scored on; the cost is piecewise smooth as a result, and the pool of 102
    starting plans is what carries the search between the pieces.
38. **A fourth controller, `mpc_blind`**: replans every move but never gives its readings to the belief.
    Current MPC does two things at once — re-solve from where the balloon really is, and learn the wind from
    its own anemometer — and the 400 km it gains over the fixed plan cannot be split between them. Against
    `mpc_blind` the difference is what the readings were worth; `mpc_blind` against the fixed plan is what
    replanning alone was worth.
39. **Goal distance as an axis**: 1,000, 2,000 and 3,000 km, which hindsight reached on 27, 21 and 14 of 32
    seeds in the distance test. 1,000 stays the main arm; the other two ask whether the ordering and the
    breaking point survive a goal that is barely reachable. A different distance is a different task, so each
    distance carries its own hindsight and is never paired against another.
40. **A deliberately miscalibrated belief**: the controller assumes the error is 0.5 or 2 times what it
    actually is, the world unchanged. Every sweep so far had the noise and the belief sharing a kernel by
    construction, which is the most unrealistic thing in the setup and the likeliest reason averaging over
    draws has never helped: with a belief that is already right, its mean is all a plan needs. If hedging
    pays anywhere, it should pay here.
41. **Nested draws**: in one small arm, N = 1, 4 and 16 are the first 1, 4 and 16 of a single pool of 16
    rather than fresh draws. Fresh draws make the arms differ in two ways at once — how many winds the plan
    saw, and which winds they happened to be — and at 32 seeds that luck is the size of the effect. Nesting
    leaves only the count. Every nested cell draws the whole pool, so the arm costs what its largest member
    costs, which is why it is three noise levels and one horizon rather than the whole ladder.
42. **The sweep is arms, not a grid.** A full factorial over noise, horizon, draws, goal distance and belief
    scale is tens of thousands of flights that mostly answer nothing, since a cell moving two knobs cannot say
    which one did the work. There is a main arm at the base setting (goal 1,000 km, calibrated belief) and one
    small arm per question, each moving a single axis away from it. Compare inside an arm. 7,904 cells.
43. **Trajectories are kept** (`--keep-path`), about 2 kB a row. Without them a question like "does it reach
    the goal and get pushed back, or circle it?" cannot be answered from a finished sweep at all, which is
    what happened to the 1,000 km sweep.

44. **The task is 2,000 km downwind**, chosen by `docs/scouting-rule.md` from twenty candidates, the only
    one both reachable (hindsight arrives on 25 of 32) and not free (a blind plan is 56% worse on a typical
    seed, and arrives on 10 of 32). 1,000 km downwind, which the goal-distance rule picked in October, turned
    out to be a free ride once the episode ended on arrival: the wind carried every controller there by move
    5 to 8 and they scored within a tenth of a percent of each other. Crosswind, upwind and random goals are
    unreachable at every distance tried, 300 km included, because the levels oppose each other at only 58% of
    points: an altitude-only balloon in this record goes downwind or nowhere.

45. **A second objective: escape** (`task.objective = "escape"`). The reach task scores a balloon on getting
    to one named point, which on an altitude-only vehicle in this record means going downwind or nowhere:
    decision 44 found no other direction reachable at any distance. So there is a second task with no goal at
    all, get as far from the start as the wind allows, where the controller is free to use whatever the levels
    offer rather than being judged on the one bearing the task happened to draw. It is written as a cost,
    minus the distance from the start summed over the moves, so lower is still better, hindsight is still the
    floor, and every reader of `cost_km` stays correct without a special case. The arrival rule does not apply
    to it; there is nowhere to arrive. In the planner it is the same code with the sign flipped and the start
    passed where the goal would be.

46. **Episode length is an axis** (`episode_lengths = (50, 80)`), because the distance arm moved the goal from
    1,000 to 3,000 km without giving the balloon any more time to reach it, so a farther goal is also a goal
    that must be reached sooner and the two cannot be told apart inside that arm. The length arm holds the
    distance and moves the clock instead, at 2,000 km and at 3,000. 80 moves is 240 h, the whole record;
    past that the wind is held at the final frame rather than carrying on, so nothing longer is honest. MPC's
    lookahead already reaches into that held region on the last few moves of an 80-move episode, which is a
    known and small artifact of the longer arm.

47. **Two more objectives: station and targets** (`task.objective`). *Station*: hold the drawn start, scored
    at every move by how far the nearest balloon is outside a circle of `task.arrival_km` round it, summed
    over the moves; zero while inside. The hinge rather than the plain distance, so the cost is the Loon
    task (time on station) and not "stay at the exact centre"; the price is no gradient while inside, where
    the candidate pool still ranks plans. *Targets*: `task.n_targets` stops chained downwind from the start,
    `distance_km / n_targets` apart along the flow at each stop, visited in any order; each unvisited stop
    costs its distance to the nearest balloon every move until one comes within the radius, so a single
    stop is exactly the reach task. Both flown by `balloon_sim/fleet.py`, also with one balloon.
48. **A fleet** (`task.n_agents`): N balloons, balloon 0 on the drawn start and the rest on a ring of
    `task.spread_km` (150 km) about it, in the same weather and toward the same points as that seed's single
    balloon. One shared belief, given every balloon's reading every move; one joint plan of N x H climbs,
    refined together against one cost. Reach and escape average the per-balloon cost; station and targets
    take the nearest balloon, so they couple the fleet. A fleet of one reproduces the single-balloon
    planner, controllers and simulator to within float error (`tests/test_fleet.py`), which is why those
    modules are left as they are and the fleet is its own module. The fleet arm flies all four objectives at
    `fleet_sizes` (4); its question is what shared readings are worth, read as MPC minus MPC not learning.

49. **The fidelity-to-transfer experiment** (`docs/fidelity-design-2026-11-06.md`, locked 2026-11-06). Simulators
    are the true wind degraded one property at a time: vertical levels, frame interval, horizontal grid,
    amplitude of variability, and error structure at equal size. MPC plans in each and flies in the truth. The
    truth is rebuilt at 18 ERA5 model levels, because a 6-level truth cannot show what finer vertical structure
    is worth, and the task is re-scouted on it. One pre-registered primary test: whether control loss tracks the
    error in the wind or the error in the differences between levels.
50. **A learned controller: PPO with one policy shared by every balloon** (`balloon_sim/rl.py`). Each
    balloon runs the same network on its own observation; one team reward, minus the objective's cost per
    move, so an episode's return is exactly minus its `cost_km`. This is MAPPO with parameter sharing (Yu et
    al. 2022); N = 1 is plain PPO. It sees the sweep's own belief, the GP conditioned on every reading the
    fleet has taken, at every level at its position; `rl_blind` never uses a reading, as mpc_blind. The
    forecast is read at a point from the error's Fourier features, blended exactly as wind_at blends the
    grid, so it equals forecast() without building a grid per episode (`tests/test_rl.py`). Sixteen
    policies: four objectives, alone and at the fleet size, learning and blind. Each is trained on 256
    tasks from seeds 100,000 and up, with sigma drawn from the ladder every episode and given to it, then
    flown on the sweep's 32 seeds at every sigma through `fleet.fly`, paired with every other controller of
    the seed. Settings are PPO's usual (`RLConfig`), not tuned: its training curve is written beside it and
    drawn by `scripts/plot_rl.py`, and is to be read before its ranking.
51. **A greedy baseline, and long flights with long horizons** (`greedy` and `flight` arms in
    `balloon_sim/cells.py`). The 2026-11-05 policies trained to a plateau within the first third of training
    and lost to MPC on every task. The greedy controller is MPC with a one-move horizon: the level whose
    believed wind does best over the next three hours. It sees what the policy sees, the belief at every
    level where the balloon is, so it separates a policy that learned badly from an input that holds too
    little; its cells sit in the arms the policies flew. The flight arm flies every objective at 50, 100, 200
    and 500 moves (6 to 62 days), with MPC and MPC not learning at horizons 1, 5, 20, 50, 100, 200 and 500
    wherever the horizon fits inside the flight, each length with its own hindsight. Past 80 moves it needs a
    record longer than the July one; a record starting on 2021-07-16 on the same grid keeps its 50-move cells
    identical to the July sweep's. The forecast error is the same stationary process at every length: the
    balloon always has a forecast as good as a day-old one, as with a forecast reissued daily.
52. **Wider views for the learned controller** (`Spec.view` in `balloon_sim/rl.py`). The 2026-11-05 policies
    saw the belief only in their own column, where MPC plans 60 hours ahead on the whole field. "patch" adds
    the belief at every level at eight points 500 km round the balloon, about the error's lengthscale.
    "ahead" adds, for every level, the vector from where drifting on that level's believed wind would put the
    balloon after 1, 4 and 16 moves to the point it is steering for: MPC's lookahead given to the policy as
    features instead of searched. "column" is the original and stays the default. "ahead" trains about 13
    times slower than "column" on a fleet of four.
53. **The fidelity design after the lab talk** (`docs/fidelity-design-2026-11-06.md`, "Changes locked
    2026-11-17"). Score is the share of control lost against coast, since the fixed-plan-to-hindsight gap is
    about zero on the undegraded copy; station keeping leads; the kind-of-error property becomes five shapes at
    one size, persistence among them; amplitude is dropped; MPC first, PPO once it works on the truth, at 5
    training seeds. The talk's other points are in `docs/directions-2026-11-17.md`.
54. **Station keeping on Pasetsky et al.'s control setup** (arXiv 2511.07761, Sec. VI, Fig. 3, their ablation's
    best values): an action every 3 min, a 12 h horizon (240 steps), a replan every 72 min
    (`PlannerConfig.replan_every = 24`, fleet controllers), 100 starting plans, 2-day episodes (960 steps),
    time within 50 km (TWR50), launches within 10 degrees of the equator. Our 3 h move carried the balloon
    about 100 km, twice the station radius, so station keeping could not be scored the way the field scores
    it. Kept from ours: the climb limit, 1.1 km per 3 h (18.3 m per step, unverified against a real balloon),
    the full field as the planner's wind (their GP-column is the grid ladder's column rung), no discount (their
    gamma is not stated). Consequences: the truth becomes hourly (the Unicorn store is), the frames ladder
    starts at 1 h, and the kernel and the 1x error size are refitted in the tropics. `coast` (never climbs) is
    the fidelity score's floor. `scripts/dry_run_station.py` checks the setup leaves room, and picks the
    optimizer, before the sweep.
55. **The fidelity score is in TWR50, and the sweep is `balloon_sim/fidelity.py`.** Score = (mean TWR50 of MPC
    on the truth − on the copy) / (mean on the truth − coast's), a ratio of means over seeds with a paired
    bootstrap interval. It replaces the cost-based share of decision 53: the dry run
    (`docs/dry-run-station-2026-11-17.md`) showed coast's summed cost so large that a TWR50 drop from 0.70 to
    0.36 read as 6% lost, and a per-seed ratio has near-zero denominators. Normalised descent is the optimizer
    (as good as L-BFGS, a fifth of the time, measured on 8 seeds). A copy is planned on as a plain field
    (`belief.Truth`), readings off. Truth: ERA5 2021-07-16, 240 h hourly, 18 levels, 30S to 30N at 2 degrees
    (`era5_tropics_jul2021_l18_1h.npz`). The fixed plan is dropped from this sweep: the score does not use
    it, and a 960-step open-loop plan is costly. 42 cells a seed, 1,344 at 32 seeds.
56. **Forecast error as people build it, swept in size** (`degrade.error_model`, `fidelity.error_cells`, decided
    2026-11-18). The constructed error shapes (offsets, flat random) and the two error measures they were built to
    separate are dropped from the reporting: the experiment reports control lost per property, and the error
    property is now the error models a simulator is actually built with. Four, each keeping its own shape and
    scaled to one size per cell: BLE's simplex noise (`env/simplex_wind_noise.py`, its five harmonics per
    component, read 2026-11-18); BLE's GP (`env/wind_gp.py`: Matern 1/2, 357 km, 326 Pa, 9.6 h); our GP fitted to
    ERA5's day-old error (BeliefConfig); and the real persistence error rescaled. Sizes 0.5, 1, 2, 3.5, 5 m/s RMS
    per component over the launch band, so a loss is put down to shape at equal size, with BLE's own size (1.05,
    measured on its code), Loon's 12 h error (3.5, BLE's code comment) and a day-old forecast here (5.0, measured)
    marked. Run at their authors' sizes only, the models would differ in size and shape at once and say more about
    BLE's settings than about the kinds of error. Pressure for the BLE models is the standard atmosphere's
    isothermal layer; km are flat at the equator (both assumed). The pre-registered two-measure test was run and
    is reported once in `docs/fidelity-results-2026-11-17.md`, not carried forward.
57. **RL is BLE's published recipe, retrained in our simulator, with readings on** (decided 2026-11-18). Read
    from `google/balloon-learning-environment` on 2026-11-18 (`agents/configs/quantile.gin`, "the same configuration
    used in our Nature paper"; `agents/networks.py`; `env/balloon_env.py`; `env/features.py`;
    `agents/marco_polo_exploration.py`, `agents/random_walk_agent.py`):
    - QR-DQN, 51 quantiles; an MLP of 8 layers (7 hidden of 600 units, ReLU); gamma 0.993; 5-step returns; Adam,
      learning rate 2e-6, eps 2e-5; batch 32; prioritized replay of 2M; an update every 4 steps; target network
      every 100; 500 transitions before learning; epsilon 0.
    - Exploration (MarcoPolo): 80% of episodes are exploratory, alternating 4 h of the policy with 2 h of a
      random walk in altitude (target pressure drifting by Gaussian steps, 100 Pa hysteresis).
    - Actions up, stay, down every 3 min. Reward 1 inside 50 km, else 0.4 * 2^(-(d - 50 km) / 100 km).
    - Observation: per level, the belief's wind as its angle to the station, its speed (squashed at 30 m/s) and
      its uncertainty, centred on the balloon's level; plus ambient features.
    Ours differs where our simulator differs, each assumed: no battery, solar or power features and no power
    penalty in the reward (our balloon has no power model); our 18 levels instead of BLE's 181 interpolated
    pressure levels (the band, 14.3 to 20.2 km, is about BLE's 5,000 to 14,000 Pa, so only the spacing differs);
    up and down are our climb limit per 3 min; the belief is KernelBelief with the measured K, so the uncertainty
    is its posterior standard deviation. Training launches use seeds from 100,000 up; the 32 test seeds never.
    **Go/no-go**, on the true wind with readings on, 5 training seeds: the mean TWR50 must beat greedy and close
    at least half of the gap from coast to MPC. Failing it is reported as a result, and no RL fidelity sweep runs.
    **Result** (2026-11-18, `docs/qrdqn-results-2026-11-18.md`): passed. Setup C (learning rate 5e-5, 3 x 256),
    chosen on validation over BLE's own (A, lr 2e-6, 8 x 600) by 0.315 to 0.310, scores 0.315 (sd 0.012, 5 seeds)
    on test against greedy 0.271 and the bar 0.187.
58. **The fidelity sweep runs with readings on, for MPC and RL alike** (decided 2026-11-18 by Shaurya). A real
    controller corrects its forecast with what it measures (BLE's does, with a GP), so a sweep without readings
    overstates the loss. The readings-off rows stay as the "copy alone" reference.
    - The copies are the reported ones: 6 level counts, 5 frame spacings, 3 grids, 4 error models x 5 sizes.
      The day-old forecast's own row is the readings arm's forecast_measured. The climb and horizon arms and the
      constructed shapes are not rerun.
    - MPC: the copy is its forecast; the belief corrects it with readings from the true wind, using the K of that
      copy's own error, measured on the eight other summer weeks (truth minus the copy) and fitted as in
      decision 55, but keeping each level's error size (a copy's kept level has none). sigma is the copy's own
      RMS error there. Sideways and time stay stationary, which a copy that keeps every k-th grid point or frame
      is not (assumed adequate, unverified; the time fit is poor for frames:3 to 12). Checks: the scaled
      day-old error gives back decision 55's K (1,055 / 715 km, 10.8 h); BLE's GP gives back its 357 km scale.
    - RL: **the copy is the simulator** (Shaurya's choice over "the copy is the forecast"). Each policy trains
      entirely inside the copy and flies in the true wind with the real day-old forecast. The simulator's
      forecast is the copy minus the real day-old error field, so the forecast error is the same in every copy
      and the same as the real one, and only the wind differs; this is how BLE builds a simulator (forecast =
      simulated wind + an error field). Without it, a copy's forecast would equal its wind and readings would
      carry nothing. Checkpoints are chosen on validation flown inside the copy, as a simulator user would;
      validation in the true wind is logged and chooses nothing. Setup C, 40M transitions, 5 seeds per copy; the
      truth's runs are the go/no-go's. Three runs share a GPU (measured 1.6x the throughput of one).
    - MPC and RL then answer different questions (how wrong may the forecast be / how wrong may the training
      simulator be) and are reported side by side, not as one number.

## Open

- The normalised score near sigma = 0, where the gap it divides by is close to zero.
- Myles's normalised descent stalls under the 6 h move (about twice L-BFGS's cost on the test wind); it stays
  as the option it is, not the default.
