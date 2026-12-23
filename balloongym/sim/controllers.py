"""The controller interface fleet.fly calls: one climb per balloon per move, in two parts

    begin(key, state)                       -> memory           once, before the first move
    act(memory, key, state, move, reading)  -> climbs, memory   at every move

`reading` is the wind each balloon measures where it is at that move. Memory is whatever the controller carries from
one move to the next, such as its plan and its readings.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax

from balloongym.sim.dynamics import State


class Controller(NamedTuple):
    begin: Callable[[jax.Array, State], Any]
    act: Callable[[Any, jax.Array, State, jax.Array, jax.Array], tuple[jax.Array, Any]]
