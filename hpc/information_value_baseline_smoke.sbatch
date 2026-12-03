#!/bin/bash
#SBATCH --job-name=pyro-iv-baseline-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:20:00
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/baseline
test "$(git rev-parse HEAD)" = 38401973cac76e692f3c4b9e39cb84d0d6412b90
export PYRO_OUTPUTS=/scratch/yy5919/pyro-information-value-20261203/baseline-results
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro 'python scripts/run_experiment.py --config configs/experiments/reframed_dev_av_v2.toml --stage generate --runs "ad-AV-P0-qwen*" --limit 4'
