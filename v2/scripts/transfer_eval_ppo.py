"""Score PPO station-keeping policies (scripts/transfer_train_ppo.py) with the existing scorer, scripts/transfer_eval.py.

    python scripts/transfer_eval_ppo.py --manifest records/era5_test_coarse/manifest.json --sigma-ms 3.2 --coast \
        --policy limited-s1=runs/ppo1/full-limited-s1/params_best.npz --out scores/ppo1/limited.jsonl

transfer_eval.py runs unchanged: the same manifest checks, launches, padding, sigma and rows. Only its three
policy hooks are swapped: load_policy reads a PPO params .npz (checking its shapes against PPOConfig's network),
coast_params gives a PPO network whose greedy action is always STAY, and make_scorer flies PPO's greedy action
through transfer_train_ppo.evaluate (qrdqn.evaluate with the action swapped, held for PPOConfig.repeat steps).
Read config.json beside each checkpoint, or pass --ppo-config PATH for standalone weights.
Every policy must agree on the decision interval. Network shapes cannot identify it.
"""
import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym.sim import station_env  # noqa: E402
from scripts import transfer_eval  # noqa: E402
from scripts.transfer_train_ppo import PPOConfig, evaluate, init_params, unflatten  # noqa: E402

SHAPES = None


def _shapes(params):
    return {net: [tuple(x.shape for x in layer) for layer in params[net]] for net in ("actor", "critic")}


def template(n_levels: int, config: PPOConfig) -> dict:
    return jax.eval_shape(lambda k: init_params(k, station_env.obs_size(n_levels), config), jax.random.key(0))


def load_policy(path: str, _qr_template) -> dict:
    with np.load(path) as f:
        params = unflatten({k: f[k] for k in f.files})
    transfer_eval._need(_shapes(params) == SHAPES, f"{path}: not a PPO policy of the frozen network (want {SHAPES})")
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params)


def coast_params(_qr_template) -> dict:
    params = jax.tree.map(lambda s: jnp.zeros(s.shape, jnp.float32), TEMPLATE)
    w, b = params["actor"][-1]
    params["actor"][-1] = (w, b.at[station_env.STAY].set(1.0))
    return params


def make_scorer(config: station_env.EnvConfig):
    compiled = []

    @jax.jit
    def score(params, sigma, truth, forecast, missions):
        compiled.append(True)
        return evaluate(params, config._replace(sigma=sigma), truth, forecast, missions, CONFIG.repeat)

    return score, compiled


def replay_config(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--ppo-config", type=Path)
    opts, remaining = parser.parse_known_args(argv)
    inputs = argparse.ArgumentParser(allow_abbrev=False)
    inputs.add_argument("--manifest", required=True, type=Path)
    inputs.add_argument("--policy", action="append", default=[], metavar="NAME=PATH")
    args, _ = inputs.parse_known_args(remaining)
    configs = [opts.ppo_config] if opts.ppo_config else []
    for item in args.policy:
        name, sep, path = item.partition("=")
        if not (name and sep and path):
            inputs.error("--policy requires NAME=PATH")
        adjacent = Path(path).with_name("config.json")
        if adjacent.is_file():
            configs.append(adjacent)
        elif opts.ppo_config is None:
            inputs.error(f"{adjacent} missing. Supply --ppo-config with the training run's repeat.")
    config = None
    for source in dict.fromkeys(configs):
        fields = json.loads(source.read_text())
        repeat = fields.get("repeat")
        if type(repeat) is not int or repeat <= 0 or 960 % repeat:
            inputs.error(f"{source}: explicit integer repeat must divide 960 steps")
        if config is not None and repeat != config.repeat:
            inputs.error(f"{source}: repeat {repeat} conflicts with {config.repeat}. Score different cadences separately.")
        if config is None:
            config = PPOConfig(**fields)
    return config or PPOConfig(), args.manifest, remaining


def main(argv=None):
    global SHAPES, TEMPLATE, CONFIG
    config, path, argv = replay_config(sys.argv[1:] if argv is None else argv)
    manifest = json.loads(path.read_text())
    CONFIG = config
    TEMPLATE = template(len(manifest["altitude_km"]), config)
    SHAPES = _shapes(TEMPLATE)
    transfer_eval.load_policy, transfer_eval.coast_params, transfer_eval.make_scorer = load_policy, coast_params, make_scorer
    transfer_eval.main(argv)


if __name__ == "__main__":
    main()
