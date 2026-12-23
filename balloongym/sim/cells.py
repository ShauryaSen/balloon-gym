"""The random keys of a launch"""

import jax


def keys(seed: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The launch, the forecast error and the flight, each drawn from the seed alone, so every controller and setting
    flown with one seed meets the same launch, error pattern and noise"""
    return tuple(jax.random.split(jax.random.key(seed), 3))  # type: ignore[return-value]
