#!/bin/bash
#SBATCH --job-name=pyro-grounded-minimal-probe
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
GA_BASE=/scratch/yy5919/pyro-grounded-actions-20261205
GA_PARENT=/scratch/yy5919/pyro-information-value-20261203/context-probe-v1
cd "$GA_BASE/code-v2"
test "$(git rev-parse HEAD)" = "$(cat "$GA_BASE/v2-source.sha")"
test -f "$GA_BASE/probe-v2/manifest.json"
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro "python scripts/probe_grounded_minimal.py --parent $GA_PARENT --output $GA_BASE/probe-v2"
