"""duration1's paired trainer on tiny synthetic patches: unpaired it is matched2's trainer; paired, every episode
ends at the same step in both arms, restarts on the same patch, and each arm bootstraps from its own observation."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import make_task
from balloongym.env import StationEnv
from balloongym.sim import qrdqn
from balloongym.wind import Wind
from scripts import duration
from scripts import transfer_local as local

SHAPE = (len(local.HOURS), len(local.ALTITUDE_KM), len(local.OFFSETS_KM), len(local.OFFSETS_KM), 2)
C = qrdqn.QRConfig(envs=4, batch=4, hidden=16, layers=2, replay=400, warmup=8, n_step=3, target_every=3,
                   policy_phase=5, explore_phase=3)


def patches(east, count=4, seed=0):
    """`count` patches, eastward wind east[n % len(east)] m/s plus small noise; forecast = truth - noise"""
    rng = np.random.default_rng(seed)
    truth = rng.normal(0, 0.5, (count, *SHAPE)).astype(np.float32)
    for n in range(count):
        truth[n, ..., 0] += east[n % len(east)]
    return local.stack(truth, truth - rng.normal(0, 1.0, truth.shape).astype(np.float32))


@pytest.fixture(scope="module")
def setup():
    slow, fast = patches([2.0, -2.0]), patches([40.0, -40.0, 2.0, 25.0], seed=1)  # 40 m/s leaves 500 km in ~3.5 h
    task = make_task("station_keeping", n_moves=96)
    env = StationEnv.build(task, Wind(*(local.one(f, 0) for f in slow))).config._replace(sigma=3.2, n_moves=96)
    return dict(slow=slow, fast=fast, env=env, missions=local.patch_missions(4))


def leaves_equal(a, b):
    return all(bool(jnp.array_equal(x, y)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def test_unpaired_is_matched2s_trainer(setup):
    start, run = duration.make(C, setup["env"], setup["slow"], setup["fast"], setup["missions"], paired=False)
    key = jax.random.key(3)
    mine, _ = run(start(jax.random.fold_in(key, 0)), jax.random.fold_in(key, 1), 60)
    for n, p in enumerate((setup["slow"], setup["fast"])):
        ref_start, ref_run, _ = local.local_qrdqn().make(C, setup["env"], *p, setup["missions"], dynamic=True)
        ref, _ = ref_run(ref_start(jax.random.fold_in(key, 0), p.earlier, setup["missions"]), jax.random.fold_in(key, 1), 60, *p,
                         setup["missions"])
        assert leaves_equal(mine[n], ref)
    assert local.qrdqn.env is not None and duration.qrdqn.env.__name__ == "balloongym.sim.station_env"  # shared code untouched


def test_paired_ends_restarts_and_bootstraps_together(setup):
    steps = 200  # past 96 moves: time ends happen too
    start, run = duration.make(C, setup["env"], setup["slow"], setup["fast"], setup["missions"], paired=True)
    (a, b), (_, _, stats) = run(start(jax.random.key(5)), jax.random.key(6), steps)
    stats = {k: np.asarray(v) for k, v in stats.items()}
    assert stats["patch_mismatch"].sum() == stats["move_mismatch"].sum() == stats["start_mismatch"].sum() == 0
    np.testing.assert_array_equal(stats["steps_ended_a"], stats["steps_ended_b"])
    end_a, end_b = np.asarray(a[1].end[:steps]), np.asarray(b[1].end[:steps])
    np.testing.assert_array_equal(end_a, end_b)
    assert stats["edge_b"].sum() > 0 and stats["cut_a"].sum() == stats["edge_b"].sum() - stats["edge_both"].sum()
    assert stats["time_ends"].sum() > 0 and stats["edge_a"].sum() < stats["edge_b"].sum()
    # every stored end is a truncation: its next observation is that arm's own pre-reset observation, not the restart's
    t, e = np.nonzero(end_a)
    nxt_a, nxt_b = np.asarray(a[1].next_obs[:steps]), np.asarray(b[1].next_obs[:steps])
    obs_a = np.asarray(a[1].obs[:steps])
    later = t + 1 < steps
    assert np.any(nxt_a[t[later], e[later]] != obs_a[t[later] + 1, e[later]])  # the next row starts a fresh episode
    assert not np.array_equal(nxt_a[t, e], nxt_b[t, e])  # own observations, never the partner's
    # replay sampling bootstraps through every end (no terminal flags): discount gamma ** n_used > 0
    batch, _ = qrdqn.replay_sample(jax.random.key(0), a[1], C)
    assert np.all(np.asarray(batch[4]) > 0)


def test_unpaired_durations_differ_so_pairing_matters(setup):
    start, run = duration.make(C, setup["env"], setup["slow"], setup["fast"], setup["missions"], paired=False)
    (a, b), _ = run(start(jax.random.key(5)), jax.random.key(6), 120)
    assert not np.array_equal(np.asarray(a[1].end[:120]), np.asarray(b[1].end[:120]))


def test_arm_b_does_not_see_arm_a_before_the_first_end(setup):
    start, run = duration.make(C, setup["env"], setup["slow"], setup["slow"], setup["missions"], paired=True)
    base = start(jax.random.key(1))
    learner = base[0][0]._replace(params=jax.tree.map(lambda x: x + 0.1, base[0][0].params))
    other = ((learner, *base[0][1:]), base[1])
    (_, b1), _ = run(jax.tree.map(jnp.copy, base), jax.random.key(2), 10)
    (_, b2), _ = run(jax.tree.map(jnp.copy, other), jax.random.key(2), 10)
    assert not np.asarray(b1[1].end[:10]).any()
    np.testing.assert_array_equal(np.asarray(b1[1].obs[:10]), np.asarray(b2[1].obs[:10]))
    np.testing.assert_array_equal(np.asarray(b1[1].action[:10]), np.asarray(b2[1].action[:10]))


def test_refuses_mismatched_grids(setup):
    bad = setup["fast"]._replace(truth=setup["fast"].truth._replace(lat=setup["fast"].truth.lat + 1))
    with pytest.raises(ValueError, match="patch grid"):
        duration.make(C, setup["env"], setup["slow"], bad, setup["missions"])
