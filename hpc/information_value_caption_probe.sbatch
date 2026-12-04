#!/bin/bash
#SBATCH --job-name=pyro-iv-caption-probe
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/analysis-v4
test "$(git rev-parse HEAD)" = 5c7856c6f19ffade2415cb22d9433afe34a87ff7
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro 'python scripts/probe_information_caption_plan.py --root /scratch/yy5919/pyro-information-value-20261203/dev-v5 --output /scratch/yy5919/pyro-information-value-20261203/caption-plan-probe-v1'
