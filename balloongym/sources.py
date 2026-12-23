"""Where an environment's wind comes from, and when it changes.

    Fixed(wind)                 one wind for every episode: a record, a split, the synthetic field
    Pool(["a.npz", "b.npz"])    several records; the environment moves to the next every `every` episodes
    Generator(sample)           new wind from a generative model, `sample(i)` for chunk i = 0, 1, 2, ..., each
                                generated in a background thread while the current one is flown

A generator plugs in through one function: `sample(i)` returns a `Wind`, or a record's arrays as a dict (u, v
shaped (time, level, lat, lon), hours, altitude_km, latitude, longitude, and optionally forecast_u, forecast_v;
balloongym.wind.from_arrays reads them). Chunk i should be a fixed function of i, so a run is reproducible.
`synthetic_generator()` is one built on the synthetic field, for tests and for trying the interface.

A chunk is a stretch of weather, global or regional, long enough for an episode (2 days for station keeping,
6.25 days for the others, plus a day of history for the persistence forecast). Many episodes fly in one chunk,
each from its own launch place and time, so a generator is asked for a chunk every `every` episodes, not every
episode; as long as generating one chunk takes less time than flying `every` episodes, the environment never
waits.

Every wind of a source has the same grid shape, so a change of wind needs no recompiling. What the environment
calibrates once, from the source's first wind, stays fixed: station keeping's forecast error size and, with
kernel="fit", the belief's kernel.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

from balloongym import wind as winds
from balloongym.wind import Wind


def shape(w: Wind) -> tuple:
    return tuple(w.truth.uv.shape)


def _check(first: Wind, w: Wind, label: str) -> Wind:
    if shape(w) != shape(first):
        raise ValueError(f"{label} has grid {shape(w)}, but the source's first wind has {shape(first)}: every wind of a "
                         "source needs one grid shape (regrid or cut it to match)")
    return w


class WindSource:
    rotates: bool = False

    def first(self) -> Wind:
        raise NotImplementedError

    def next(self) -> Wind:
        """The wind to fly next (a rotating source moves on; a fixed one gives the same wind)"""
        return self.first()

    @property
    def label(self) -> str:
        return type(self).__name__


class Fixed(WindSource):
    def __init__(self, wind: Wind, label: str = "wind"):
        self.wind, self._label = wind, label

    def first(self) -> Wind:
        return self.wind

    @property
    def label(self) -> str:
        return self._label


class Pool(WindSource):
    """Records (paths or Winds) flown in turn, in an order shuffled by `seed`. At most two are held in memory: the
    one flown and the next, loaded in the background."""

    rotates = True

    def __init__(self, items: Sequence[str | Wind], seed: int = 0):
        if len(items) < 1:
            raise ValueError("a pool needs at least one record")
        self.items = list(items)
        self.order = np.random.default_rng(seed).permutation(len(self.items))
        self.i = 0
        self._pool = ThreadPoolExecutor(1)
        self._first = self._load(self.order[0])
        self._next: Future | None = None
        self._prefetch()

    def _load(self, j: int) -> Wind:
        item = self.items[int(j)]
        return winds.load(item) if isinstance(item, str) else item

    def _prefetch(self) -> None:
        j = self.order[(self.i + 1) % len(self.items)]
        self._next = self._pool.submit(self._load, j)

    def first(self) -> Wind:
        return self._first

    def next(self) -> Wind:
        self.i += 1
        w = _check(self._first, self._next.result(), f"record {self.items[int(self.order[self.i % len(self.items)])]}")
        self._prefetch()
        return w

    @property
    def label(self) -> str:
        return f"pool of {len(self.items)}"


class Generator(WindSource):
    """New wind from `sample(i)` for chunk i = start, start + 1, ...; chunk i + 1 is generated while chunk i flies"""

    rotates = True

    def __init__(self, sample: Callable[[int], Any], start: int = 0, label: str = "generator"):
        self.sample, self.i, self._label = sample, start, label
        self._pool = ThreadPoolExecutor(1)
        self._first = self._make(start)
        self._next = self._pool.submit(self._make, start + 1)

    def _make(self, i: int) -> Wind:
        out = self.sample(i)
        return out if isinstance(out, Wind) else winds.from_arrays(out)

    def first(self) -> Wind:
        return self._first

    def next(self) -> Wind:
        self.i += 1
        w = _check(self._first, self._next.result(), f"chunk {self.i}")
        self._next = self._pool.submit(self._make, self.i + 1)
        return w

    @property
    def label(self) -> str:
        return self._label


def synthetic_generator(start: int = 0, **kwargs) -> Generator:
    """A generator whose chunk i is the synthetic field with seed i (balloongym.wind.synthetic's arguments apply)"""
    return Generator(lambda i: winds.synthetic(seed=i, **kwargs), start, "synthetic generator")


def random_generator(kind: str = "gp", start: int = 0, **kwargs) -> Generator:
    """A generator whose chunk i is balloongym.wind.random_field(kind, seed=i): a fresh random wind every chunk"""
    return Generator(lambda i: winds.random_field(kind, seed=i, **kwargs), start, f"random {kind}")
