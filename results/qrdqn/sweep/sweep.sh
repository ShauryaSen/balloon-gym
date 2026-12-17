#!/bin/bash
#SBATCH --job-name=rl-sweep
#SBATCH --partition=dean
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=480
#SBATCH --array=0-58
#SBATCH --output=/home/sps252/balloon-sim/results/qrdqn/sweep/task-%a.log
# three runs share one GPU (measured: about 1.6x the throughput of one at a time)
cd ~/balloon-sim
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.28
for k in 0 1 2; do
  LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID*3+k+1))p" results/qrdqn/sweep/runs.txt)
  [ -z "$LINE" ] && continue
  read SEED COPY <<< "$LINE"
  DIR=results/qrdqn/sweep/$(echo $COPY | tr ":@" "--")-s$SEED
  [ -f $DIR/test.json ] && continue
  ~/.local/bin/uv run --extra gpu scripts/train_qrdqn.py --record records/era5_tropics_jul2021_l18_1h.npz --seed $SEED \
    --steps 312500 --chunk 2500 --eval-every 20000 --copy $COPY --out $DIR \
    --set learning_rate=5e-5 --set layers=3 --set hidden=256 > $DIR.log 2>&1 &
done
wait
