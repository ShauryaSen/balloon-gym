"""PPO for station keeping, the second learned baseline: BLE's observation and reward (balloongym.sim.station_env) and
one categorical policy over up, stay and down.

The actor and the critic are separate tanh MLPs with orthogonal initialisation. A policy chooses once every `repeat`
steps and holds that command between choices; the decision's reward is the discounted sum over the held steps, scaled
by (1 - gamma) so values lie in [0, 1]. The update is PPO's clipped surrogate with GAE, a squared value error and an
entropy bonus, under Adam with global-norm clipping. Rollouts never cross an episode's end, and the critic's value at
the last observation bootstraps the return there too: an episode ends on time and the observation holds no clock.
Evaluation flies the most likely command. balloongym.train.train_station_ppo is the training loop.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from balloongym.sim import station_env
from balloongym.sim.dynamics import State, distance_km
from balloongym.sim.qrdqn import N_ACTIONS, Missions


class PPOConfig(NamedTuple):
    hidden_layers: int = 2  # in each of the two networks
    hidden: int = 256
    learning_rate: float = 3e-4
    anneal: bool = True
    rollout: int = 240  # vector steps per update (divides 960)
    epochs: int = 4
    minibatches: int = 8
    gamma: float = 0.993  # the discount per 3 min step, as QR-DQN's
    lam: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    adam_eps: float = 1e-5
    envs: int = 128
    repeat: int = 1  # steps each command is held (divides the rollout)


STATION_PPO = PPOConfig(learning_rate=1e-3, entropy_coef=0.03, repeat=10)  # the published policies' settings


# --- the networks -------------------------------------------------------------------------------------------------


def _mlp(key, sizes, gain_out):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        gain = gain_out if i == len(sizes) - 2 else jnp.sqrt(2.0)
        layers.append((jax.nn.initializers.orthogonal(gain)(k, (a, b), jnp.float32), jnp.zeros(b, jnp.float32)))
    return layers


def init_params(key, n_in: int, c: PPOConfig) -> dict:
    """{"actor", "critic"}, each a list of (weights, biases)"""
    ka, kc = jax.random.split(key)
    body = [n_in] + [c.hidden] * c.hidden_layers
    return {"actor": _mlp(ka, body + [N_ACTIONS], 0.01), "critic": _mlp(kc, body + [1], 1.0)}


def _forward(layers, x):
    for w, b in layers[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = layers[-1]
    return x @ w + b


def logits_of(params, obs):
    return _forward(params["actor"], obs)


def value_of(params, obs):
    return _forward(params["critic"], obs)[..., 0]


def act(params, obs):
    """The most likely command, as validation and the test fly it"""
    return jnp.argmax(logits_of(params, obs), axis=-1)


def flatten(params) -> dict:
    """The weights as named arrays, for an .npz"""
    return {f"{net}_{i}_{j}": np.asarray(x) for net in ("actor", "critic") for i, layer in enumerate(params[net])
            for j, x in enumerate(layer)}


def unflatten(arrays) -> dict:
    """flatten's inverse"""
    out = {}
    for net in ("actor", "critic"):
        n = 1 + max(int(k.split("_")[1]) for k in arrays if k.startswith(net + "_"))
        out[net] = [(jnp.asarray(arrays[f"{net}_{i}_0"]), jnp.asarray(arrays[f"{net}_{i}_1"])) for i in range(n)]
    return out


# --- flying -------------------------------------------------------------------------------------------------------


def evaluate(params, config: station_env.EnvConfig, truth, forecast, m: Missions, repeat: int = 1) -> jax.Array:
    """The share of steps within the radius per mission, flown by `act` with each command held `repeat` steps"""

    def one(start, slat, slon):
        s = station_env.reset(config, start, slat, slon)

        def decide(carry, _):
            s, obs = carry
            a = act(params, obs)

            def stepper(carry, _):
                s, obs = carry
                s, obs, _, _ = station_env.env_step(config, truth, forecast, s, a)
                inside = distance_km(s.balloon.lat, s.balloon.lon, slat, slon) < config.radius_km
                return (s, obs), inside

            return jax.lax.scan(stepper, (s, obs), None, length=repeat)

        _, inside = jax.lax.scan(decide, (s, station_env.observe(config, forecast, s)), None, length=config.n_moves // repeat)
        return jnp.mean(inside)

    return jax.vmap(one)(m.start, m.station_lat, m.station_lon)


def make(c: PPOConfig, config: station_env.EnvConfig):
    """(episodes, rollout, update, optimiser): new episodes for every balloon, a rollout of `size` steps, and one PPO update"""
    optimiser = optax.chain(optax.clip_by_global_norm(c.max_grad_norm), optax.scale_by_adam(eps=c.adam_eps))

    @jax.jit
    def episodes(key, forecast, missions):
        n = missions.station_lat.shape[0]
        i = jax.random.randint(key, (c.envs,), 0, n)
        start = State(*(f[i] for f in missions.start))
        s = jax.vmap(lambda st, la, lo: station_env.reset(config, st, la, lo))(start, missions.station_lat[i], missions.station_lon[i])
        return s, jax.vmap(lambda x: station_env.observe(config, forecast, x))(s)

    def body(params, truth, forecast, carry, key):
        s, obs = carry
        logits = logits_of(params, obs)
        value = value_of(params, obs)
        a = jax.random.categorical(key, logits)
        logp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], axis=1)[:, 0]

        def hold(s, _):  # the decision's env steps; its reward is their discounted sum
            s, obs, reward, _ = jax.vmap(lambda si, ai: station_env.env_step(config, truth, forecast, si, ai))(s, a)
            return s, (obs, reward)

        s2, (obs2, rewards) = jax.lax.scan(hold, s, None, length=c.repeat)
        reward = jnp.sum(rewards * (c.gamma ** jnp.arange(c.repeat))[:, None], axis=0)
        return (s2, obs2[-1]), (obs, a, logp, value, reward)

    @functools.partial(jax.jit, static_argnums=5, donate_argnums=(1, 2))
    def rollout(params, s, obs, key, wind, size):
        truth, forecast = wind
        (s, obs), traj = jax.lax.scan(lambda carry, k: body(params, truth, forecast, carry, k), (s, obs),
                                      jax.random.split(key, size // c.repeat))
        return s, obs, traj, value_of(params, obs)

    def loss(params, batch):
        obs, a, old, adv, ret = batch
        logits = logits_of(params, obs)
        every = jax.nn.log_softmax(logits)
        logp = jnp.take_along_axis(every, a[:, None], axis=1)[:, 0]
        ratio = jnp.exp(logp - old)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - c.clip, 1 + c.clip) * adv))
        vf = 0.5 * jnp.mean((value_of(params, obs) - ret) ** 2)
        entropy = -jnp.mean(jnp.sum(jnp.exp(every) * every, axis=1))
        stats = {"pg": pg, "vf": vf, "entropy": entropy, "kl": jnp.mean((ratio - 1) - (logp - old)),
                 "clipped": jnp.mean(jnp.abs(ratio - 1) > c.clip)}
        return pg + c.value_coef * vf - c.entropy_coef * entropy, stats

    @jax.jit
    def update(params, opt_state, traj, last_value, key, lr):
        obs, a, logp, value, reward = traj
        reward = reward * (1.0 - c.gamma)
        g = c.gamma ** c.repeat  # discount per decision

        def gae(carry, x):
            adv_next, v_next = carry
            r, v = x
            adv = r + g * v_next - v + g * c.lam * adv_next
            return (adv, v), adv

        _, adv = jax.lax.scan(gae, (jnp.zeros_like(last_value), last_value), (reward, value), reverse=True)
        ret = adv + value
        data = tuple(x.reshape((-1,) + x.shape[2:]) for x in (obs, a, logp, adv, ret))
        size = data[0].shape[0]
        per = size // c.minibatches

        def epoch(carry, k):
            order = jax.random.permutation(k, size)

            def minibatch(carry, i):
                params, opt_state = carry
                pick = jax.lax.dynamic_slice(order, (i * per,), (per,))
                (_, stats), grads = jax.value_and_grad(loss, has_aux=True)(params, tuple(d[pick] for d in data))
                steps, opt_state = optimiser.update(grads, opt_state, params)
                params = optax.apply_updates(params, jax.tree.map(lambda g: -lr * g, steps))
                return (params, opt_state), stats

            return jax.lax.scan(minibatch, carry, jnp.arange(c.minibatches))

        (params, opt_state), stats = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, c.epochs))
        stats = jax.tree.map(jnp.mean, stats)
        stats["explained_variance"] = 1 - jnp.var(ret - value) / (jnp.var(ret) + 1e-12)
        return params, opt_state, stats

    return episodes, rollout, update, optimiser
