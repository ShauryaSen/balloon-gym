"""Score PPO station-keeping policies (scripts/transfer_train_ppo.py) with the existing scorer, scripts/transfer_eval.py.

    python scripts/transfer_eval_ppo.py --manifest records/era5_test_coarse/manifest.json --sigma-ms 3.2 --coast \
        --policy limited-s1=runs/ppo1/full-limited-s1/params_best.npz --out scores/ppo1/limited.jsonl

transfer_eval.py runs unchanged: the same manifest checks, launches, padding, sigma and rows. Only its three
policy hooks are swapped: load_policy reads a PPO params .npz (checking its shapes against PPOConfig's network),
coast_params gives a PPO network whose greedy action is always STAY, and make_scorer flies PPO's greedy action
through transfer_train_ppo.evaluate (qrdqn.evaluate with the action swapped, held for PPOConfig.repeat steps).
--ppo-config takes the run's config.json (network shape and repeat); every run of the table shares one.
"""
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


def main(argv=None):
    global SHAPES, TEMPLATE, CONFIG
    argv = list(sys.argv[1:] if argv is None else argv)
    config = PPOConfig()
    if "--ppo-config" in argv:  # the frozen network's shape, from a run's config.json
        i = argv.index("--ppo-config")
        fields = json.loads(Path(argv[i + 1]).read_text())
        config = PPOConfig(**fields)
        del argv[i:i + 2]
    manifest = json.loads(Path(argv[argv.index("--manifest") + 1]).read_text())
    CONFIG = config
    TEMPLATE = template(len(manifest["altitude_km"]), config)
    SHAPES = _shapes(TEMPLATE)
    transfer_eval.load_policy, transfer_eval.coast_params, transfer_eval.make_scorer = load_policy, coast_params, make_scorer
    transfer_eval.main(argv)


if __name__ == "__main__":
    main()
