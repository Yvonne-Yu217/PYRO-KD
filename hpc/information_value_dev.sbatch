#!/bin/bash
#SBATCH --job-name=pyro-iv-dev
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
# Submit only after the corrected four-window smoke has been inspected.
cd /scratch/yy5919/pyro-information-value-20261203/code-v3
test "$(git rev-parse HEAD)" = 6387fb194b131632fc5f578fa85ddf5022259d1d
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro 'python scripts/run_information_value.py --config configs/experiments/reframed_dev_av_v2.toml --output /scratch/yy5919/pyro-information-value-20261203/dev-v3 --stage dev'
