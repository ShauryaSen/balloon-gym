#!/bin/bash
#SBATCH -J loon1-sum
#SBATCH -p default_partition
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH --requeue
#SBATCH -o /share/dean/sps252/balloongym-transfer/loon1/logs/sum-%j.log
set -e
cd /share/dean/sps252/balloongym-transfer/loon1
ls work/parts/part-*.npz | wc -l
/share/dean/sps252/balloongym-transfer/venv/bin/python code/summarize.py work/parts work/rows.npz work/flights.json
sha256sum work/flights.json
/share/dean/sps252/balloongym-transfer/venv/bin/python code/stations.py work/rows.npz /share/dean/sps252/balloongym-transfer/v2/era5_pool work/stations.json 2>&1 | grep -v -i cuda | tail -5; sha256sum work/stations.json
