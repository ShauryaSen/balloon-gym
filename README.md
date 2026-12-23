# BalloonGym

BalloonGym is a fast, configurable JAX and Gymnasium benchmark for stratospheric balloon control across three
48-hour reference missions: station keeping, fleet area coverage, and targeted observation. Balloons steer only by
changing altitude in winds that are separate from the controller's forecasts and onboard measurements.

[Weather data on Hugging Face](https://huggingface.co/datasets/ssen-dev/balloongym-era5) · [Missions](docs/missions.md) · [Configuration](docs/configuration.md) ·
[Extending](docs/extending.md) · [Reproducing the paper](docs/reproducing.md)

![The three reference missions: station keeping, fleet area coverage and targeted observation](docs/missions.png)

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/ShauryaSen/balloon-gym.git
cd balloon-gym
pip install -e .              # on an NVIDIA GPU: pip install -e ".[gpu]"
python examples/quickstart.py # about a minute on a laptop, no download
```

## Quickstart (Gymnasium)

```python
import gymnasium as gym
import balloongym as bg  # registers BalloonGym/StationKeeping-v0, AreaCoverage-v0, TargetedObservation-v0

env = gym.make("BalloonGym/StationKeeping-v0")
obs, info = env.reset(options={"launch": 0})
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(bg.STAY)
    done = terminated or truncated
print(f"drift mean TWR50: {info['score']:.3f}")
```

`examples/quickstart.py` evaluates custom controllers on all three missions in a few seconds on synthetic wind.

## Evaluate a Controller

```python
import jax.numpy as jnp
import balloongym as bg

wind = bg.synthetic(hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)
task = bg.task("station_keeping")

def toward_station(obs):
    angle = obs[7:].reshape(-1, 3)[:, 1]
    best = jnp.argmin(angle) - angle.shape[0] // 2
    return jnp.where(best > 0, bg.UP, jnp.where(best < 0, bg.DOWN, bg.STAY))

res = bg.evaluate(task, wind, toward_station, seeds=8)
print("toward_station:", bg.summary(res["score"]))

# Bundled pretrained policies and paired evaluation on the 384 test2022 launches:
policy = bg.pretrained("station_keeping", "ppo", seed=1)
# test_res = bg.evaluate_split("station_keeping", "ppo", "test2022", params=policy)  # downloads 740 MB once
```

Built-in controllers: `"drift"` (all missions), `"fompc"` (`station_keeping`), `"greedy_steering"` (`area_coverage`,
`targeted_observation`), `"qrdqn"` (`station_keeping`, `params=`), and `"ppo"` (all missions, `params=`).

## Reference Baselines (`test2022`, 384 launches)

Mean mission score, with the standard deviation over five training runs. `python scripts/reproduce_table.py` reruns it.

| Controller | Station keeping (%) | Fleet area coverage (%) | Targeted observation (%) |
|---|---|---|---|
| Passive drift | 5.7 | 6.9 | 4.8 |
| FOMPC | 23.1 | — | — |
| Greedy steering | — | **11.5** | **10.9** |
| QR-DQN | 25.3 ± 0.5 | — | — |
| PPO | **25.5 ± 0.4** | 9.3 ± 0.5 | 5.7 ± 0.2 |

## Controlled Experiments (`bg.task`, `bg.config`, `gym.make`)

| Paper study / factor | Setting or helper | Docs / example |
|---|---|---|
| Atmospheric fidelity (vertical levels) | `bg.with_levels(wind, n)` | `examples/controlled_experiments.py` |
| Training weather (source & span) | `bg.synthetic`, `balloongym.wind.random_field`, `bg.load` | `examples/custom_wind.py` |
| Forecast uncertainty | `bg.with_forecast_error(wind, rms_ms, seed=...)`, `forecast=` | `scripts/study_forecast_error.py` |
| Model mismatch (powered balloon) | `physics="powered"`, `physics_features=False` | [docs/missions.md](docs/missions.md) |
| Multi-agent coordination | `planning="joint"` vs `"independent"` | [docs/missions.md](docs/missions.md) |
| Information sharing | `sharing="shared"` vs `"private"` / `"none"`, `memory=` | [docs/missions.md](docs/missions.md) |
| Long-horizon task allocation | `window_hours=`, `n_balloons=`, `episode_hours=` | [docs/missions.md](docs/missions.md) |
| Custom training reward | `reward=fn` | `examples/custom_reward.py` |

See [docs/configuration.md](docs/configuration.md) for saving, replaying, and comparing configurations (`bg.compare`).

## Train

```python
from balloongym.train import FLEET_RL, SETUP_C, STATION_PPO, train_fleet, train_qrdqn, train_station_ppo
```

`examples/train.py` runs a tiny end-to-end `train_qrdqn` -> `bg.save_policy` -> `bg.load_policy` -> `bg.evaluate` cycle.

## Data and Reproducing the Paper

The 24 ERA5 benchmark records (`valid2021` with 128 launches and `test2022` with 384 launches) are hosted on
[Hugging Face](https://huggingface.co/datasets/ssen-dev/balloongym-era5) and download automatically on first `bg.evaluate_split` call into `$BALLOONGYM_RECORDS` (default `~/.cache/balloongym`),
verified against `splits.RECORD_SHA256`. See [docs/reproducing.md](docs/reproducing.md) for `scripts/reproduce_table.py`,
the study scripts, and `paper/tables.py`. The adapted cBottle checkpoint used in Section 6.2 is not public yet.

## Project Layout

```text
balloongym/     core package, JAX environments, Gymnasium wrappers, pretrained weights
docs/           missions, configuration, reproduction, and extension guides
examples/       quickstart, custom mission/wind/reward, adaptive planner, controlled experiments
scripts/        CLI evaluation, training, table reproduction, and study scripts
paper/          manuscript source, evidence CSV/JSONs, figures, and paper/tables.py
tests/          unit, integration, golden, and paper-evidence tests
```

## Citing and License

Licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) for third-party attributions including Google's Balloon
Learning Environment and Copernicus ERA5). Cite via [CITATION.cff](CITATION.cff).
