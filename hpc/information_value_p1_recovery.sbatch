#!/bin/bash
#SBATCH --job-name=pyro-iv-p1-recovery
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/code-v4
test "$(git rev-parse HEAD)" = 8a2b542d1a4ceb4e01cbb475ed1747894c0a9602
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro 'python scripts/run_information_value.py --config configs/experiments/reframed_dev_av_v2.toml --output /scratch/yy5919/pyro-information-value-20261203/dev-v4 --stage generate --prior P1'
