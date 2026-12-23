# Missions, Explicit Launches, and Settings

BalloonGym has three reference missions (`station_keeping`, `area_coverage`, and `targeted_observation`), all 48-hour
flights with 24-hour persistence forecasts and 18-level winds.

| Mission | Fleet | Action | Score (`res["score"]`) | Reference controllers |
|---|---|---|---|---|
| `station_keeping` | 1 balloon | Discrete (`UP`, `STAY`, `DOWN`) every 3 min | TWR50: fraction of steps within 50 km | `drift`, `fompc`, `qrdqn`, `ppo` |
| `area_coverage` | 4 balloons on 250 km ring | Continuous climb rate in `[-1, 1]` every 1 h | Mean share of 500 km disk under 100 km footprints | `drift`, `greedy_steering`, `ppo` |
| `targeted_observation` | 4 balloons on 250 km ring | Continuous climb rate in `[-1, 1]` every 1 h | Share of 32 `(site, 6 h window)` slots seen within 50 km | `drift`, `greedy_steering`, `ppo` |

All settings are accepted by `bg.task(name, **settings)`, `bg.config(name, **settings)`, and `gym.make(id, **settings)`.

## Shared Settings

| Setting | Default | Meaning |
|---|---|---|
| `n_balloons` | `1` (station), `4` (fleet) | Number of balloons |
| `episode_hours` | `48.0` | Episode length in hours |
| `physics` | `"kinematic"` | `"kinematic"` or `"powered"` (BLE superpressure balloon, `balloongym.physics`) |
| `physics_features` | `True` | `False` hides powered-balloon state columns so kinematic policies can fly `physics="powered"` |
| `day_of_year` | `None` | Record hour 0 day for the powered balloon's sun (`None` uses each split window's date or 181) |
| `sharing` | `"shared"` | Wind readings used to correct the forecast: `"shared"`, `"private"`, or `"none"` (`station_keeping` only) |
| `forecast` | `"given"` | `"given"` (`wind.earlier`) or `"truth"` (diagnostic oracle) |
| `sigma_ms` | `3.2` | Forecast-error scale assumed by the GP correction (m/s per component) |
| `planning` | `"joint"` | Planner mode: `"joint"` or `"independent"` |

## Explicit Launches

By default every launch is drawn deterministically from its seed. Any component can be fixed instead; the seed still
draws the rest.

### Station keeping (`bg.task("station_keeping", ...)`)

- `station=(lat, lon)`: fixed station coordinates (`None` places it at balloon 0's launch).
- `launch=(lat, lon, altitude_km)`: explicit start (or one tuple per balloon for `n_balloons > 1`).
- `launch_hours=h`, or `launch_utc` + `record_utc` (ISO 8601): explicit start time.

### Fleet missions (`missions.FleetConfig` / `missions.Mission`)

| Setting | Default | Meaning |
|---|---|---|
| `centre` | `None` | Region centre `(lat, lon)`; `None` draws in `lat_min..lat_max` |
| `formation` | `"ring"` | `"ring"` (`spread_km` around `launch_centre`), `"colocated"`, or `"explicit"` (`launch`) |
| `launch_centre` | `None` | Ring or colocated launch centre; `None` is `centre` |
| `launch` | `()` | With `formation="explicit"`: `((lat, lon, altitude_km), ...)` |
| `launch_hours` / `launch_utc`, `record_utc` | `None` / `""` | Explicit start time |
| `sites` | `()` | Explicit `((lat, lon), ...)` observation sites (`n_sites` of them) |
| `windows` | `()` | Explicit `((open, close), ...)` hours after launch for all sites, or one tuple per site |
| `window_hours` | `None` | Override drawn window duration without moving site locations or opening times |
| `memory` | `48` | Number of recent wind readings kept in the fleet buffer |
| `latency_hours` | `0.0` | Delay before teammates' readings become usable (`sharing="shared"` only) |
| `measure_minutes` | `None` | Measurement interval in minutes (`None`: once per decision) |
| `energy_weight` | `0.0` | `physics="powered"`: reward penalty per Wh drawn by pumps (score unchanged) |
| `soc_floor` | `0.0` | `physics="powered"`: disable pumping below this battery fraction |
| `start_soc` | `None` | `physics="powered"`: initial battery fraction (`None`: 0.95) |

```python
import balloongym as bg

task = bg.task(
    "targeted_observation",
    n_balloons=2,
    centre=(0.0, 30.0),
    formation="explicit",
    launch=((0.5, 29.0, 16.0), (-0.5, 31.0, 18.0)),
    launch_utc="2022-07-05T06:00",
    record_utc="2022-06-30T00:00",
    n_sites=1,
    sites=((0.0, 30.0),),
    windows=((0.0, 2.0), (12.0, 14.0)),
)
wind = bg.synthetic(hours=240, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)
res = bg.evaluate(task, wind, "drift", seeds=2)
print(f"explicit targeted observation mean={bg.summary(res['score'])['mean']:.3f}")
```

## Powered Balloon and Energy Metrics

With `physics="powered"`, `bg.evaluate` and `missions.flights` also report `failed` (plus `pump_wh`,
`battery_change_wh`, `min_soc`, `failed_hours`, `paused_hours` on fleet missions, and `battery_min_wh`, `pump_wh`,
`battery_change_wh` on single-balloon `station_keeping`). When a powered balloon fails (burst, zero superpressure, or
depleted battery), evaluation drifts it at its last altitude to the end of the 48-hour horizon so every launch is scored
over the full episode.
