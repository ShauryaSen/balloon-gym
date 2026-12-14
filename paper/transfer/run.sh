#!/bin/bash
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=25
#SBATCH --job-name=layers-test
#SBATCH --output=layers-%j.log
set -eu
export JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$HOME/balloongym/v2"
test "$(git -C "$HOME/balloongym" rev-parse HEAD)" = 3fa87ae4ff90c7f741c57c35d03c08b53db462c3
/scratch/sps252/balloongym-venv/bin/python -u fly.py
