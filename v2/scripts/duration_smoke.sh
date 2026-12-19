#!/bin/bash
#SBATCH --job-name=bg-duration-smoke
#SBATCH --partition=gpu,default_partition
#SBATCH --gres=gpu:nvidia_rtx_6000_ada_generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=01:00:00
#SBATCH --output=logs/smoke-%j.log
# Gate 2 (GPU): a short paired run on the real records with the full 128-launch validation, for throughput, the
# exit mix and the duration checks the full runs repeat. Also reports (does not gate on) GPU bit-equality.
set -euo pipefail
py=/share/dean/sps252/balloongym-transfer/venv/bin/python
bulk=/share/dean/sps252/balloongym-transfer
root=$HOME/balloongym-transfer
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
sha256sum -c --quiet SHA256SUMS
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
"$py" -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
valid=("$root"/records/era5_val/*.npz); test "${#valid[@]}" -eq 12
"$py" scripts/duration.py check --data "$bulk/matched2/records" --steps 40 --paired-steps 400 --report "scores/check-gpu-${SLURM_JOB_ID:-local}.json" || echo "gpu bit-equality: not exact (reported only)"
out="$bulk/duration1/runs/smoke-${SLURM_JOB_ID:-local}"
"$py" scripts/duration.py train --data "$bulk/matched2/records" --valid "${valid[@]}" --seed 1 --steps 5000 \
  --eval-every 2500 --out "$out"
"$py" - "$out" <<'PY'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
for arm in ("ble", "cbottle_calibrated"):
    t = json.loads((out / arm / "trained.json").read_text())
    assert t["transitions"] == 5000 * 128 and t["patch_mismatch"] == t["move_mismatch"] == t["start_mismatch"] == 0, t
    assert (out / arm / "params_best.npz").exists() and (out / arm / "params_last.npz").exists()
    print(arm, t)
rows = [json.loads(l) for l in (out / "curve.jsonl").read_text().splitlines()]
assert all(r["steps_ended_a"] == r["steps_ended_b"] for r in rows)
print("minutes", rows[-1]["minutes"])
PY
echo smoke-ok
