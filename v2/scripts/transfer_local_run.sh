#!/bin/bash
#SBATCH --job-name=bg-local-smoke
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=smoke-%j.log
# Paired smoke of transfer_local.py: BLE ble-env against local ERA5, 12 patches each, CPU only. Not a training run.
# Submit from a frozen copy of v2 (balloongym/, scripts/): sbatch scripts/transfer_local_run.sh
set -euo pipefail
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/scratch/sps252/balloongym-venv/bin/python}
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
ble="$root/records/ble_env/manifest.json"
train=("$root"/records/era5_train/*.npz)
valid=("$root"/records/era5_val/*.npz)
test "${#train[@]}" -eq 12
test "${#valid[@]}" -eq 12
out="$root/runs/$(basename "$PWD")/smoke-${SLURM_JOB_ID:-local}"
args=(--valid "${valid[@]}" --seed 1 --patches 12 --steps 20 --eval-every 20 --chunk 20 --valid-missions 12)

SECONDS=0
"$py" scripts/transfer_local.py --source ble --ble-manifest "$ble" "${args[@]}" --out "$out/ble"
echo "ble arm ${SECONDS}s"; SECONDS=0
"$py" scripts/transfer_local.py --source era5 --train "${train[@]}" "${args[@]}" --out "$out/era5"
echo "era5 arm ${SECONDS}s"; SECONDS=0

"$py" - "$out" "$ble" "${#train[@]}" "${train[@]}" "${valid[0]}" <<'EOF'
"""Pair checks on the real records: matched launches, each arm's forecast, and truncation at the box edge"""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from balloongym import make_task, wind
from balloongym.env import StationEnv
from balloongym.sim import station_env
from balloongym.sim.dynamics import State
from scripts import transfer_local as local
from scripts.evaluate import load_params

out, ble_path, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
train, valid = [Path(p) for p in sys.argv[4:4 + n]], sys.argv[4 + n]

# the two runs differ only in where the training winds came from
runs = {a: json.loads((out / a / "manifest.json").read_text()) for a in ("ble", "era5")}
for key in ("seed", "valid", "steps", "chunk", "eval_every", "config", "sigma_ms", "patch", "valid_forecast"):
    assert runs["ble"][key] == runs["era5"][key], key
assert len(runs["ble"]["train"]) == len(runs["era5"]["train"]) == n
assert min(h for v in runs["ble"]["valid"] for h in v["start_hours"]) >= 24
for a in runs:
    load_params(str(out / a / "params_best.npz"))

patches = {"ble": local.ble_patches(ble_path, n)[0], "era5": local.era5_patches(sorted(train), n, 0)[0]}
missions = local.patch_missions(n)

# same seed: same initial weights, patch draws, launch states and exploration
config = local.SETUP_C._replace(replay=1280)
starts = {}
for a, w in patches.items():
    env = StationEnv.build(make_task("station_keeping"), wind.Wind(*(local.one(f, 0) for f in w))).config._replace(sigma=local.SIGMA_MS)
    start = local.local_qrdqn().make(config, env, *w, missions, dynamic=True)[0]
    carry = start(jax.random.fold_in(jax.random.key(1), 0), w.earlier, missions)
    s, _, explorer = carry[2]
    starts[a] = jax.tree.leaves((carry[0].params, s.env.balloon, s.env.station_lat, s.env.station_lon, s.patch, explorer))
assert all(np.array_equal(x, y) for x, y in zip(starts["ble"], starts["era5"]))
print("matched: validation panel, initial weights, 128 training launches, exploration")

# forecasts: BLE's own field (not a lag of the truth), ERA5 the truth 24 h earlier; validation persistence
segments = json.loads(ble_path.read_text())["segments"][:n]
with np.load(ble_path.parent / segments[0]["file"]) as f:
    at = np.searchsorted(f["hours"], local.HOURS)
    np.testing.assert_array_equal(patches["ble"].earlier.uv[0, ..., 0], f["forecast_u"][at][:, ::-1])
for a, w in patches.items():
    lagged = bool(np.array_equal(w.earlier.uv[:, 4:], w.truth.uv[:, :-4]))
    assert lagged == (a == "era5"), a
    error = float(jnp.sqrt(jnp.mean((w.truth.uv - w.earlier.uv) ** 2)))
    print(f"{a}: training forecast error {error:.2f} m/s per component (sigma given to the policy {local.SIGMA_MS})")
v = local.RecordSet([Path(valid)])[0]
np.testing.assert_array_equal(v.earlier.uv[4:], v.truth.uv[:-4])


# truncation: hold altitude from every launch for a whole episode
def flights(w):
    env = StationEnv.build(make_task("station_keeping"), wind.Wind(*(local.one(f, 0) for f in w))).config._replace(sigma=local.SIGMA_MS)

    def one(start, patch):
        def step(s, _):
            s, _, _, done = local.env_step(env, *w, s, station_env.STAY)
            return s, (done, s.balloon.lat, s.balloon.lon)

        return jax.lax.scan(step, local.reset(env, start, patch, 0.0), None, length=env.n_moves)[1]

    return jax.jit(jax.vmap(one))(missions.start, missions.station_lat)


for a, w in patches.items():
    done, lat, lon = (np.asarray(x) for x in flights(w))
    first = done.argmax(1)  # the step that ends the episode
    assert done.any(1).all()
    edge = []
    for p, k in enumerate(first):
        on = lat[p, k] in (w.truth.lat[0], w.truth.lat[-1]) or lon[p, k] in (w.truth.lon[0], w.truth.lon[-1])
        assert on or k == done.shape[1] - 1, (a, p, k)
        edge.append(bool(on))
    assert lat.min() >= w.truth.lat[0] and lat.max() <= w.truth.lat[-1] and lon.min() >= w.truth.lon[0] and lon.max() <= w.truth.lon[-1]
    hours = (first[np.array(edge)] + 1) * 0.05
    print(f"{a}: coasting leaves the box in {sum(edge)}/{n} patches, median {np.median(hours) if len(hours) else float('nan'):.1f} h")
print("PASS")
EOF
echo "checks ${SECONDS}s"
