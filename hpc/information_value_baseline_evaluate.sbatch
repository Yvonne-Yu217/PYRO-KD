#!/bin/bash
#SBATCH --job-name=pyro-iv-baseline-eval
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/analysis-v1
test "$(git rev-parse --short=7 HEAD)" = 0f74a2e
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''
source hpc/config.sh
in_env ro 'python scripts/evaluate_information_baseline.py --baseline /scratch/yy5919/pyro-information-value-20261203/baseline --root /scratch/yy5919/pyro-information-value-20261203'
