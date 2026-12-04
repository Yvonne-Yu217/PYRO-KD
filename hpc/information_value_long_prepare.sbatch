#!/bin/bash
#SBATCH --job-name=pyro-iv-long-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/code-long-v7
test "$(git rev-parse HEAD)" = ea536006d2ce71a3308ff5085084fdd598d1183d
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4
source hpc/config.sh
in_env ro 'python scripts/run_information_value.py --config configs/experiments/information_value_video_mme.toml --output /scratch/yy5919/pyro-information-value-20261203/long-qa-v7 --stage prepare --qa --audio-qa'
