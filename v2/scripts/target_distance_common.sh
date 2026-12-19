# Sourced by the targetdistance1 job scripts: paths and environment. Run from the frozen snapshot
# ~/balloongym-transfer/targetdistance1 (fleet3's code plus scripts/target_distance*).
root=$HOME/balloongym-transfer
bulk=/share/dean/sps252/balloongym-transfer
py=$bulk/venv/bin/python
data=$bulk/matched2/records
out_root=$bulk/targetdistance1
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
valid=("$root"/records/era5_val/*.npz)
test "${#valid[@]}" -eq 12
manifest=$root/records/era5_test_coarse/manifest.json
fleet3_scores=$root/scores/fleet3/fleet-targets
sha256sum -c --quiet SHA256SUMS
