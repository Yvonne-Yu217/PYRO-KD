#!/bin/bash
#SBATCH --job-name=pyro-iv-facts-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:20:00
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/code-v1
test "$(git rev-parse HEAD)" = ddc45ddb525c27ea2dd50fcf6e1b3b0ff7c15051
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro 'python scripts/run_information_value.py --config configs/experiments/reframed_dev_av_v2.toml --output /scratch/yy5919/pyro-information-value-20261203/dev-v1 --stage facts --limit 4'
