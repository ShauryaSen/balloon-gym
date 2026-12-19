"""v2's own `missions.draw`, loaded without JAX, for checking distance_geometry against it.

balloongym.missions needs JAX and Gymnasium. Where they are installed, the real functions are imported. Otherwise
`PilotConfig`, `Launch` and `draw` are cut out of v2/balloongym/missions.py with `ast` and run against small stand-ins
for JAX, `records.start_hours` and the wind field. The geometry (rng draws, offsets) is v2's own source either way.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import sys
import types
from pathlib import Path
from typing import NamedTuple

import numpy as np

V2 = Path(__file__).resolve().parents[3] / "v2"
GLOBAL_LON = np.arange(0.0, 360.0, 2.0)


class _Field:
    """The wind field draw() reads: axes only"""

    def __init__(self):
        self.hours = np.arange(0.0, 121.0)
        self.lat = np.arange(-30.0, 30.1, 2.0)
        self.lon = GLOBAL_LON
        self.altitude_km = np.array([14.3, 20.2])


class _Wind:
    truth = _Field()


def load():
    """(PilotConfig, draw) from v2, real or cut out"""
    try:
        sys.path.insert(0, str(V2))
        from balloongym import missions  # noqa: PLC0415

        return missions.PilotConfig, lambda seed, cfg: missions.draw(seed, cfg, _Wind()), "imported"
    except ImportError:
        pass
    finally:
        if sys.path and sys.path[0] == str(V2):
            sys.path.pop(0)

    def module(name, source=None, attrs=None):
        m = types.ModuleType(name)
        m.__dict__.update(attrs or {})
        return m

    spec = importlib.util.spec_from_file_location("mission_scores_ref", V2 / "balloongym" / "mission_scores.py")
    sys.modules["balloongym"] = module("balloongym")
    sys.modules["balloongym.sim"] = module("balloongym.sim")
    sys.modules["balloongym.sim.dynamics"] = module("balloongym.sim.dynamics", attrs={"EARTH_RADIUS_M": 6_371_000.0})
    scores = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scores)

    def start_hours(seed, episode_hours, hours):  # the start hour does not touch the geometry
        return 0.0

    class State(NamedTuple):
        lat: object
        lon: object
        altitude_km: object
        hours: object

    jnp = types.SimpleNamespace(asarray=lambda a, dtype=None: np.asarray(a), float32=np.float32)
    records = types.SimpleNamespace(HISTORY_HOURS=24.0, MARGIN_HOURS=12.0, start_hours=start_hours)
    is_global = lambda lon: bool(abs(float(lon[-1] - lon[0]) + float(lon[1] - lon[0]) - 360.0) < 1e-3)  # noqa: E731
    tree = ast.parse((V2 / "balloongym" / "missions.py").read_text())
    keep = [n for n in tree.body if (isinstance(n, ast.ClassDef) and n.name in ("PilotConfig", "Launch"))
            or (isinstance(n, ast.FunctionDef) and n.name == "draw")]
    assert {getattr(n, "name") for n in keep} == {"PilotConfig", "Launch", "draw"}, "missions.py changed shape"
    ns = {"np": np, "jnp": jnp, "scores": scores, "records": records, "State": State, "is_global": is_global,
          "dataclass": dataclasses.dataclass, "NamedTuple": NamedTuple, "Wind": _Wind, "__name__": "missions_cut",
          "__annotations__": {}}
    cut = types.ModuleType("missions_cut")  # dataclasses looks its module up in sys.modules
    sys.modules["missions_cut"] = cut
    ns = cut.__dict__ | ns
    cut.__dict__.update(ns)
    exec(compile(ast.Module(keep, []), "missions.py(cut)", "exec"), cut.__dict__)  # noqa: S102
    ns = cut.__dict__
    return ns["PilotConfig"], lambda seed, cfg: ns["draw"](seed, cfg, _Wind()), "cut out with ast"
