# BalloonGym configuration decisions

Working design record, 19 December 2026. Decisions describe intended scope. Verify implementation and validation before claiming support in the paper.

**Scope rule.** Require research precedent or a compelling new question before adding complexity. Keep numerical defaults in the reference mission table and detailed switches in documentation. A useful feature does not require another paper experiment.

## Section 3.1 — Balloon dynamics and fleet configuration

### Settled vehicle models

| Model | Decision it introduces |
|---|---|
| Idealized altitude control (kinematic, default) | Which wind layer is worth the climb? |
| Powered superpressure | Is changing altitude worth spending battery energy now? |
| Valve and ballast | When is it worth irreversibly releasing lifting gas or ballast? |

Defer a separate passive vehicle. Retain drift as a baseline.

For powered superpressure only, separate the model used in training or prediction from the one used to evaluate flight. Use the full model for the detailed superpressure reference. Keep the default kinematic mission distinct from a simplified superpressure model.

If reusable and validated, support the five planning approximations in [Pasetsky et al., Table I and Figure 3c](https://arxiv.org/pdf/2511.07761#page=4). Otherwise prioritize simplified, intermediate and full presets (φ₀, φ₂, φ₄). Their study varied the planner's model. It does not establish that a reduced model is valid for physical evaluation or RL training. Document the levels outside the main text. No new sweep planned.

Paper allocation: a three-row vehicle table and a short paragraph on model detail. Only list validated capabilities as available.

### Settled fleet design

- One vehicle model per fleet. Vary fleet size and specify starting positions explicitly or sample them reproducibly. A shared starting location and a ring are both lists of positions. Defer mixed vehicles and specialized formation menus.
- Allow one controller to issue all actions or each balloon to decide separately. Set measurement sharing independently. Four balloons remain the reference for coverage and timed visits.
- Precedent includes [Haroon and Schuler](https://arxiv.org/abs/2510.03823) on fleet size and decentralized execution and [Rossi et al.](https://www.federico.io/pdf/Rossi.Saboia.Krishnamoorthy.Hook.ea.Acta23.pdf) on multiple balloons and observation opportunities.

## Section 3.2 — Atmospheric environment

### Agreed design scope

**Researcher workflow.** Set a place, UTC start time, initial altitude and mission once. Choose historical replay, generated weather or a supplied record. BalloonGym should load and validate compatible records directly, with clear errors for missing coverage. Expose a single launch interface across all three missions. Downloading records or running a generator may require preparation. Generated weather for a date is a plausible sample, not a reconstruction of that day.

**Research precedent.** Brown, Linz and Leidich (2024), [Seasonal and geographic viability of high altitude balloon navigation](https://doi.org/10.1038/s41598-024-71445-9), Scientific Reports 14, 21861. Cite for why location and season matter to station keeping. [BLE](https://github.com/google/balloon-learning-environment/blob/master/balloon_learning_environment/env/balloon_arena.py) samples starts. [RL-HAB](https://github.com/USNavalResearchLaboratory/RL-HAB) already supports regional and monthly evaluation with prepared weather files. Demonstrate direct scenario specification across missions rather than claiming first support for geography. [cBottle](https://arxiv.org/abs/2505.06474) generates weather fields independently of the balloon launch.

1. **Where and when.** Specify launch latitude, longitude, initial altitude and UTC date/time separately from the station or mission region. Support fixed scenarios and seeded sampling in a chosen region and date range. Use coordinates and dates only where meaningful and supported by the record. Local synthetic winds may have only relative coordinates and time. [Geographic and seasonal precedent](https://www.nature.com/articles/s41598-024-71445-9).
2. **What moves the balloon.** Accept historical, generated and user-supplied wind fields through one record format. Use ERA5 for the reference test. Generators are examples of data sources, not required runtime dependencies. Preserve source, coverage, units and data version for replay.
3. **What detail to preserve.** Let researchers supply grids of different resolution. Prepare changes to vertical, horizontal or temporal sampling outside the simulator. Document one interpolation convention and boundary handling. No extra selector for every transformation. Use the 2/6/18-height study as the example.
4. **What the controller knows.** Keep the wind driving the flight separate from the forecast and measurements. Decide information settings next. A fixed flight can be replayed with a different forecast.

## Proposed decisions for author review

The following items are recommendations, not implementation claims. Keep five categories in the paper. Evaluation applies across them. The evidence notes below are research leads. Use the scope and qualifications here when interpreting them.

### 1. Mission

Expose duration and the task-specific inputs below. Keep one raw score per reference task.

| Task | Fixed reference | Custom settings |
|---|---|---|
| Station keeping | Fraction of 48 h within 50 km (TWR50) | Station coordinates and radius. Rename the score for a different radius. |
| Area coverage | Four 100 km footprints in a 500 km radius disk. Average the covered fraction over time, counting overlap once. | Region centre, region radius and footprint radius |
| Targeted observation | Eight sites within 50 km during four six-hour openings each. Each site and window can score once. | List of sites, visit radius and opening times |

In the flat, continuous disk approximation, four footprints cover at most 4 × (100/500)² = 16%. This is a scale reference. Grid scoring can differ. Keep raw coverage. Do not infer the fleet can sustain this bound.

Training incentives can change without changing the score. Example: reward proximity to the centre while scoring all time inside 50 km equally. Defer moving targets, event discovery and alternate objectives. [Mission evidence](config-research/missions.md) · [Loon](https://doi.org/10.1038/s41586-020-2939-8)

### 2. Information — forecast

Default to yesterday's wind at the corresponding time and location (24 h persistence). Allow a separate forecast record. Perfect information is a privileged diagnostic. Generated errors are controlled stress tests. Neither is an operational forecast.

For external forecasts store issue time, first available time and valid times. At a decision expose only data already released. Never derive a future forecast from wind occurring after the decision. In particular, a rolling 24 h lag cannot supply leads beyond 24 h from a fixed decision without future data. Document whether controllers see a local vertical profile or a wider map. Treat these as separate access conditions. Preserve source resolution in metadata.

Leave planning horizon, forecast correction and learned uncertainty estimates to controllers or shared documented observation processing. Defer ensembles and menus of synthetic error models. [Forecast evidence](config-research/forecasts.md) · [FOMPC §§V–VI](https://arxiv.org/pdf/2511.07761)

### 3. Information — measurements and sharing

Compare no explicit local wind readings, own readings, and shared fleet readings. Keep forecast access constant. State which positions, mission status and past actions are visible. A controller can infer motion from successive positions even without an explicit wind reading. Do not claim no wind information. An estimate built from shared readings belongs to the shared condition.

Record measurement time and availability. Fix and disclose reference cadence, noise and delay per task. Defer radio range, bandwidth, dropouts and variable delay. Joint action selection and access to shared data are different. A central policy seeing every private stream has shared access in practice. No claim that data sharing necessarily improves control. [Sensing evidence](config-research/sensing.md) · [Fleet coordination](https://arxiv.org/pdf/2510.03823)

### 4. Controller

Keep the actions used to obtain published reference scores. Station keeping uses up, hold or down every 3 min. Fleets use one bounded climb-rate command per balloon each hour. Keep vehicle-specific commands and safety limits explicit. Log requested and applied actions. Do not impose a new universal action format on existing results.

Expose time, vehicle state, mission geometry and progress, authorized weather and teammate information. Include applicable resources and safety flags. Allow a controller to retain its own history and reset it between flights. Permit per-balloon or joint decisions. Separate physics step, action interval, replanning frequency and planning horizon. Defer built-in memory architectures. [Controller evidence](config-research/controllers.md)

### 5. Standardized evaluation

Freeze the mission, vehicle, launch list, weather, allowed information, action interface and timing, failure handling and scoring for each reference. Changing evaluation conditions creates a custom comparison. Rerun relevant baselines under the same conditions. Controller internals and training rewards may differ. Declare any extra training information. If methods received different inputs, describe them as end-to-end systems.

Report raw scores, matched differences on the same launches, five-run variation where available, and per-window results. For uncertainty resample the twelve weather windows together across methods and account for training seeds. Preserve matching only where seeds were deliberately paired. Explain limited year coverage. Select on training or 128 validation launches in 2021. Reserve 384 launches in twelve 2022 windows for evaluation and label follow-ups prompted by these scores as exploratory. Disclose compute and decision cost. [Evaluation evidence](config-research/evaluation.md)

## Paper budget

Section 3: three missions, five research questions, one worked example. Section 4: one reference-settings table, evaluation rules and timing. Section 6: wind layers and forecast reliability. Put configuration keys, custom cases and secondary checks in documentation or the appendix. No new experiments required to approve this design.
