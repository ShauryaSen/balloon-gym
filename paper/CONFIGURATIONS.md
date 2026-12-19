# BalloonGym configuration brief for Rohan

## Why this matters now (Dec 19, 2026)

The paper is now *BalloonGym: A Fast, Configurable Benchmark for Stratospheric Balloon Control* ([draft](outline.pdf), [framing](FRAMING.md)). Configurability is the first of three design principles, so Section 3 of the paper claims what you build here. Each configurable component should open an RL research question:

| Configurable component | Relevant RL research | Example research question |
| --- | --- | --- |
| Mission | Long-horizon planning | How should agents prioritize time-sensitive objectives? |
| Balloon and fleet | Multi-agent RL | How can balloons coordinate to maximize collective coverage? |
| Environment | Generalization | How does atmospheric diversity affect policy robustness? |
| Information | Partial observability | How should agents balance forecasts against local observations? |
| Controller | Model-based RL | When does planning outperform learned control? |

## What exists vs. what is missing (checked in `v2/balloongym`, Dec 19)

**Works today.** Three missions. Fleet settings in `PilotConfig` (duration, decision interval, balloon count, ring radius, region radius, footprint, site count, window length). Station settings in `make_task` (step size, radius, forecast error). Two balloon models (`physics="kinematic"` or `"ble"`). Weather from ERA5 records, user arrays (`from_arrays`), cBottle and Earth2 adapters, synthetic. A forecast separate from the true wind (record's own, or 24 h persistence). Any user policy through `evaluate`. Fixed 2021 validation and 2022 test splits. Own vs shared readings for station-keeping fleets and MPC.

**Missing, in priority order.**

1. One configuration object across all three missions (today: `make_task` for station keeping, `PilotConfig` for fleet, different names).
2. Explicit launches: lat/lon, UTC time and altitude per balloon. Today launches are drawn from a seed (centre within ±10°, random longitude, altitude and start hour).
3. Fleet start positions other than the evenly spaced ring.
4. Explicit observation sites and window times (today only count and length are set).
5. Configuration export/replay and a reference-vs-custom label on every result.
6. Communication settings for the fleet missions: the fleet training environment (`missions.make_env`) always pools readings; no private mode, no delay or limits anywhere.
7. Powered (BLE) balloon in fleet training (`Mission.check` rejects it; reference controllers can fly it).
8. An energy-aware objective or constraint (battery exists only inside the BLE model).
9. Measurement cadence separate from the simulation step.
10. Gymnasium registration for the two fleet missions (only station keeping and on-hold tasks are registered).
11. A documented way to obtain and prepare the ERA5 records on a clean machine.

Items 1–5 and 11 are mostly plumbing. Items 6–8 are feature work. Items 2–6 back sentences already in the paper draft.

**Release goal.** A researcher can reproduce a reference mission, change one meaningful condition, and tell exactly which results remain comparable. This is a design brief. Proposed controls require tests before they become paper claims.

## Five categories for the public interface

Use the same five headings in the research guide and examples. Keep the underlying settings explicit.

| Category | Settings | First example |
|---|---|---|
| Mission | Objective, duration, scoring geometry, sites and time windows | Reduce opening duration from 6 h to 2 h |
| Balloon and fleet | Dynamics, physical limits, count, initial formation | Compare two and four balloons at the same ring radius |
| Environment | Launch place and UTC time, weather source and grid | Replay the same mission in two weather records |
| Information | Forecast, sensors, measurement cadence and communication | Compare a supplied forecast with yesterday's wind |
| Controller | Planner, learned or user policy, memory, decision interval | Replace steering by a rule with joint assignments |

Evaluation applies across all five. Store the launch centre in the environment and relative positions in the fleet. Keep physical winds independent of what a controller is allowed to see. A change in any reference condition, including action cadence, creates a custom comparison.

Separate the physical design from the control choices. A rate-limited climb is an idealization. The powered superpressure model uses a pump and valve. A future valve-and-ballast model would ask when to spend a finite supply of ballast. Treat it as a proposed extension pending validation. A free-drifting policy is already useful for comparison and does not by itself implement passive balloon physics.

## Contract

Ship one versioned reference configuration per mission. A reference score fixes the mission, vehicle, launch list, weather and forecast records, observation permissions, decision times, horizon, scoring and failure rules. The algorithm and its documented training recipe may differ. For comparisons specifically about training weather, also fix the algorithm, budget, selection procedure and paired seeds.

Allow a custom copy of any reference. Every output includes the resolved settings, record hashes, random seeds, launch coordinates and times, controller version and per-launch scores. Changing any evaluation condition labels the result custom and records the differences. Two controllers using the same custom scenario can still be compared. A custom run must never silently inherit the paper score label. Keep existing calls working. Store controller metadata separately from the identifier for shared evaluation conditions.

## Controls and acceptance criteria

| Control | Starting point in v2 | Release behavior to implement or verify | Research question |
|---|---|---|---|
| Mission | Three public tasks in [task](../v2/balloongym/__init__.py) | Expose exactly the three reference tasks. Keep other objectives experimental. | Can one control approach handle distinct goals? |
| Launch and geography | Seeded launches and fleet latitude range in [missions](../v2/balloongym/missions.py) | Support a fixed UTC time, lat/lon and altitude per balloon, or a reproducible sampled list. Keep station or region centre separate from launch. Validate weather coverage, history and horizon. | Can a balloon recover from an off-centre launch? |
| Fleet | Fleet size and starting ring radius | One or more balloons in custom fleet runs. Ring, co-located, or explicit positions. Keep shared versus individual decisions separate from what sensors can be read. | What does adding a fifth balloon buy? |
| Vehicle | [Simple climb model and BLE physics](../v2/balloongym/physics.py) on selected paths | Simple climb and sink limits, altitude band. For the powered model document battery, pump, sunlight, failure behavior and valid controllers. Reject unsupported combinations. | How does a limited energy budget change the best action? |
| Weather | [Custom wind arrays](../v2/examples/my_wind.py) and saved records | Load historical, generated or user fields through one validated format. Record units, grid, height, times and source. Use explicit regional boundaries and wrap global longitude. | How much wind detail is worth preserving? |
| Forecast | Separate forecast fields or 24-hour persistence | Hold physical winds fixed while swapping a user forecast, yesterday’s wind, or a privileged perfect forecast for diagnosis. Make forecast age distinct from observation frequency and assumed uncertainty. | Which controllers tolerate forecast mistakes? |
| Measurements and communication | Shared readings in fleet policies. Other paths differ. | Define forecast-only, forecast plus own measurements, and forecast plus fleet measurements. Specify cadence and latency. Enforce permissions before constructing policy inputs, including corrected forecasts. | Does sharing measurements improve coverage? |
| Mission parameters | [Fleet defaults](../v2/balloongym/missions.py) and [station settings](../v2/balloongym/tasks.py) | Expose duration, decision interval, station radius, region size, footprint, explicit sites and opening times. Keep a 50 km station score separately named if the custom radius changes. | What happens when a six-hour visit window shrinks to two? |
| Controller and evaluation | [Built-ins, user functions and fixed splits](../v2/balloongym/benchmark.py) | Publish action and observation shapes, units, controller memory reset, supported model combinations and per-flight results. Distinguish training reward from evaluation score. | Can a new policy beat a rule with the same information? |

## Reference configurations to preserve

- **Station keeping.** One balloon starting on station, 48 h, one decision every 3 min. Score the fraction of time within 50 km (TWR50).
- **Area coverage.** Four balloons on a 250 km launch ring, 500 km region radius, 100 km footprints. Average the covered fraction over time. Count overlap once.
- **Targeted observation.** Same fleet geometry, eight sites, each open for six hours every twelve hours. Count each site-window once when any balloon comes within 50 km.
- Fleet reference flights last 48 h with hourly decisions. Preserve the paper's 2021 validation and 2022 test launch lists and current scoring conventions. Custom settings can use those weather dates without being reference scores.

## Implementation order

1. **Reproducibility first.** Add a resolved configuration export and replay, the reference/custom distinction and a compatibility table. Check against saved reference flights. A change from four balloons to two must produce a visible diff and a custom label. Document how to obtain records on a clean machine.
2. **Explicit launches and weather.** Reproduce a named launch on a user record. Reject missing time history, out-of-range coordinates and ambiguous axes. Test 359.9° to 0.1° crossing and regional exits. Measure the effect of any fix on published baselines before replacing them. Keep old results versioned.
3. **Information controls.** Fly identical launches twice with only sharing changed. Inject a measurement into balloon A. Verify B cannot see it in private mode and can use it in shared mode. Verify an unavailable forecast never enters a derived feature. Preserve observations for existing reference controllers.
4. **Vehicle support.** Publish a tested task × vehicle × controller matrix. Today the [fleet learning environment](../v2/balloongym/missions.py) requires the simple balloon and the [built-in QR-DQN evaluator](../v2/balloongym/benchmark.py) also restricts physics. Only claim combinations exercised end to end. Test a depleted battery and a night transition before expanding the powered model.

## Vehicle scope

The simple model obeys requested climb rates up to a limit. The BLE-style model represents a powered superpressure balloon with an internal air chamber, pump, valve and solar battery. These are two simulation choices, not two distinct physical balloon families. Use fixed-altitude drift as a baseline. Defer zero-pressure balloons until the team specifies payload, thermal lift, available ballast, venting and termination rules and has a validation source. [NASA overview of balloon types](https://www.nasa.gov/scientificballoons/types-of-balloons/)

## Geographic scope

[BLE samples launch regions](https://github.com/google/balloon-learning-environment/blob/master/balloon_learning_environment/utils/sampling.py#L37-L63). [cBottle](https://arxiv.org/abs/2505.06474) generates atmospheric fields. Separate selection of a place and time in a weather field from the variables conditioning its generation. Do not advertise arbitrary global launches on a tropical record.
