# BalloonGym

A stratospheric balloon steers by climbing or descending into a different wind. This repository tests how much wind detail a controller needs during training and during flight.

## Run the environment

The installable Python package lives in [v2](v2/README.md). From the repository root, with a Python environment active, run

```sh
python -m pip install -e ./v2
python - <<'PY'
import balloongym
import gymnasium as gym

env = gym.make("BalloonGym/StationKeeping-v0")
observation, info = env.reset(seed=0)
print(env.action_space, env.observation_space)
env.close()
PY
```

The quick start uses synthetic weather. The [package guide](v2/README.md) explains how to supply a wind record.

## Benchmark status

- **Station keeping** measures the fraction of a 48-hour flight spent within 50 km of the station (TWR50). The [experiment guide](paper/README.md) links each result to its data.
- **Fleet area coverage** measures how much of a region the team covers over time. The existing fleet station task counts whether any balloon holds one point.
- **Targeted observation** rewards visiting distinct measurement sites within their time windows. The existing waypoint task scores travel to a chain of points.

See the [fleet pilot](v2/MISSIONS.md) for simple steering comparisons on both tasks. Station keeping is the first task with trained controllers. Point-to-point work is on hold.

## Where to make changes

Develop the package in [v2/balloongym](v2/balloongym). The older [simulator](balloon_sim), [scripts](scripts) and [results](results) support reproducing the original experiments. The package contains its own snapshot of the simulator. Editing the older copy will not change installed BalloonGym behavior.
