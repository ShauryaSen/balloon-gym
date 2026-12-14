#!/usr/bin/env bash
# One-time setup on Unicorn, from the v2 folder of the benchmark-plan checkout:
#
#     ./scripts/setup_unicorn.sh
#
# Makes .venv (Python 3.11) with balloongym, its tests, the record builder's packages and JAX for CUDA 12, and
# the records directory named in unicorn.env. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."
source unicorn.env

command -v uv >/dev/null || { echo "uv is not on PATH. It was in ~/.local/bin for the sweeps; install it, then run this again."; exit 1; }
test -d .venv || uv venv -q -p 3.11 .venv
uv pip install -q -p .venv/bin/python -e ".[dev,records,gpu]"
mkdir -p "$BALLOONGYM_RECORDS"

.venv/bin/python - <<'CHECK'
import jax, balloongym, gymnasium, xarray, gcsfs
print("balloongym", balloongym.__version__, "| jax", jax.__version__, "| devices here:", jax.devices())
print("(no GPU on the login node is expected; training jobs ask Slurm for one)")
CHECK
echo "records go in $BALLOONGYM_RECORDS"
echo "next: ./scripts/make_records.sh"
