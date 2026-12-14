"""Generate a simple correlated random wind on the exact transfer grid, without reading ERA5 winds."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from balloongym.sim.config import BeliefConfig
from balloongym.sim.degrade import error_model
from balloongym.sim.wind import WindField


def generate(template, out, seed):
    with np.load(template) as data:
        axes = {k: np.sort(data[k].astype(np.float32)) for k in ("hours", "altitude_km", "latitude", "longitude")}
    t, alt, lat, lon = axes.values()
    shape = (len(t), len(alt), len(lat), len(lon), 2)
    # Same mean and 6 m/s fluctuations as wind.random_field, on actual nonuniform vertical coordinates.
    mean = (12 - 22 * (alt - alt.min()) / np.ptp(alt))[:, None] * np.cos(np.deg2rad(lat))
    base = jnp.zeros(shape, jnp.float32).at[..., 0].set(mean[None, :, :, None])
    field = WindField(*map(jnp.asarray, axes.values()), base)
    wind = error_model("gp_fitted", field, jax.random.key(seed), BeliefConfig(), 6., (lat.min(), lat.max()))
    uv = np.asarray(wind.uv)
    if not np.isfinite(uv).all() or not np.isclose(np.mean((uv - np.asarray(base))**2), 36., rtol=.01):
        raise ValueError("Unexpected GP fluctuation scale")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        np.savez(f, **axes, u=uv[..., 0].astype("f2"), v=uv[..., 1].astype("f2"), seed=seed, source="gp")
    print(out, shape, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    generate(args.template, args.out, args.seed)
