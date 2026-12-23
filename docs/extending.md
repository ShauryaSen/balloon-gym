# Extending BalloonGym

## Custom Controllers

Pass any JAX-traceable policy function `obs -> action` directly to `bg.evaluate` or `bg.evaluate_split`:
- `station_keeping`: `obs` has shape `(features,)` (`bg.station_features(n_levels)`), returning `bg.UP` (0), `bg.STAY` (1),
  or `bg.DOWN` (2). For `n_balloons > 1`, `obs` is `(n_balloons, features)` and the return is `(n_balloons,)` ints.
- `area_coverage` and `targeted_observation`: `obs` is `(n_balloons, features)` (`bg.fleet_features(task, n_levels)`),
  returning climb rates in `[-1, 1]` of shape `(n_balloons,)`.
- Use `repeat=k` to hold each action for `k` decisions (3-minute steps on station keeping, hourly decisions on fleets).

For stateful or non-JAX controllers, step the Gymnasium environments (`BalloonGym/StationKeeping-v0`,
`BalloonGym/AreaCoverage-v0`, `BalloonGym/TargetedObservation-v0`) with `env.reset(options={"launch": seed})`.
See `examples/adaptive_planner.py`.

## Custom Winds and Perturbations

- `bg.from_arrays(arrays)` wraps a dict with `u`, `v` of shape `(time, altitude_km, latitude, longitude)` plus the four
  coordinate arrays (and optional `forecast_u`, `forecast_v`). See `examples/custom_wind.py`.
- `bg.with_forecast(wind, forecast)` swaps the forecast (`WindField`, arrays dict, `"truth"`, or lag in hours).
- `bg.with_forecast_error(wind, rms_ms, seed=0)` sets `forecast = truth - scale * error_field` using the simulator's GP
  error kernel, keeping the physical wind and error pattern fixed while scaling `rms_ms`.
- `bg.with_levels(wind, n)` coarsens `truth` to `n` evenly spaced altitude levels interpolated back onto the full grid
  while keeping the original forecast error.

## Custom Rewards

Pass `reward=fn` (a JAX-traceable function of `info`) to `gym.make(...)`, `train_qrdqn`, `train_station_ppo`, or
`train_fleet`. Mission scores and validation checkpoint selection are never altered. See `examples/custom_reward.py`.

- Station keeping (`balloongym.env`): `distance_km`, `altitude_km`, `action`, `hours`, `radius_km`.
- Fleet missions (`missions.make_env`): `score_gain`, `hours`, `altitude_km`, `centre_km`, `pump_wh` (plus `site_km`,
  `site_open` on `targeted_observation`).

## Custom Mission Scores and Vector Environments

```python
import gymnasium as gym
import balloongym  # noqa: F401

envs = gym.make_vec("BalloonGym/AreaCoverage-v0", num_envs=16, vectorization_mode="vector_entry_point")
obs, info = envs.reset(seed=0)
obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
print("vector obs shape:", obs.shape)
```

For a new track-based fleet metric without changing the simulation, use `missions.flights` as shown in
`examples/custom_mission.py`.
