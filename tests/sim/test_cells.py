import jax

from balloongym.sim.cells import keys


def test_a_seed_draws_the_same_keys_every_time():
    data = lambda seed: [jax.random.key_data(k).tolist() for k in keys(seed)]
    assert data(3) == data(3)
    assert data(3)[0] != data(4)[0]
