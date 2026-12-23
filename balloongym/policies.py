"""Trained policies: the published ones, and saving and loading your own.

    params = bg.pretrained("station_keeping", "ppo", seed=1)
    bg.evaluate("station_keeping", wind, "ppo", params=params)
    bg.save_policy("mine.npz", params)
    bg.load_policy("mine.npz")

A policy is its weights: a list of (weights, biases) for QR-DQN, {"actor", "critic"} for station keeping's PPO and
{"pi", "v", "log_std"} for the fleet missions' PPO. The file holds them as named arrays, so one pair of functions
serves every learner.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from balloongym import missions
from balloongym.sim import ppo_station

SEEDS = (1, 2, 3, 4, 5)  # the published training runs of each learner
PUBLISHED = {"station_keeping": ("qrdqn", "ppo"), "area_coverage": ("ppo",), "targeted_observation": ("ppo",)}


def pretrained(mission: str, controller: str, seed: int = 1) -> dict | list:
    """The published weights of `controller` ("qrdqn" or "ppo") on `mission`, from training run `seed` (1 to 5)"""
    if controller not in PUBLISHED.get(mission, ()):
        offered = "; ".join(f"{m}: {', '.join(names)}" for m, names in PUBLISHED.items())
        raise ValueError(f"no published {controller!r} policy for {mission!r}. Published: {offered}")
    if seed not in SEEDS:
        raise ValueError(f"the published training runs are seeds {SEEDS[0]} to {SEEDS[-1]}, not {seed!r}")
    return load_policy(Path(__file__).parent / "pretrained" / f"{mission}-{controller}-{seed}.npz")


def save_policy(path: str | Path, params) -> Path:
    """Write a trained policy's weights to `path`, an .npz"""
    path = _npz(path)
    if learner(params) == "fleet ppo":
        missions.save_params(path, params)
        return path
    if learner(params) == "station ppo":
        arrays = ppo_station.flatten(params)
    else:
        arrays = {f"{i}_{j}": np.asarray(x) for i, layer in enumerate(params) for j, x in enumerate(layer)}
    partial = path.with_name("." + path.name)
    np.savez(partial, **arrays)
    partial.replace(path)  # the file appears only once it is whole
    return path


def load_policy(path: str | Path) -> dict | list:
    """The weights save_policy wrote"""
    path = _npz(path)
    with np.load(path) as f:
        arrays = {k: f[k] for k in f.files}
    if "log_std" in arrays:
        return missions.load_params(path)
    if "actor_0_0" in arrays:
        return ppo_station.unflatten(arrays)
    if "0_0" in arrays:
        return [(jnp.asarray(arrays[f"{i}_0"]), jnp.asarray(arrays[f"{i}_1"])) for i in range(len(arrays) // 2)]
    raise ValueError(f"{path} holds no policy written by save_policy")


def learner(params) -> str:
    """Which learner's weights these are: "qrdqn", "station ppo" or "fleet ppo" """
    if isinstance(params, (list, tuple)):
        return "qrdqn"
    if isinstance(params, dict) and "actor" in params:
        return "station ppo"
    if isinstance(params, dict) and "pi" in params:
        return "fleet ppo"
    raise ValueError("not a policy's weights: a list of layers (QR-DQN), or a dict with 'actor' (station keeping's PPO) or 'pi' "
                     "(the fleet missions' PPO)")


def n_inputs(params) -> int:
    """How many observation entries a policy reads"""
    first = {"qrdqn": lambda: params[0][0], "station ppo": lambda: params["actor"][0][0], "fleet ppo": lambda: params["pi"][0]["w"]}
    return int(first[learner(params)]().shape[0])


def _npz(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"a policy file ends in .npz, not {path.name!r}")
    return path
