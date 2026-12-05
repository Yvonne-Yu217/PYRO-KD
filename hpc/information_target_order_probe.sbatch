#!/bin/bash
#SBATCH --job-name=pyro-iv-target-order-probe
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
# Add afterok dependency on successful preparation.
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
cd "$IV_BASE/code-target-order-v1"
test "$(git rev-parse HEAD)" = "$(cat "$IV_BASE/target-order-v1-source.sha")"
test -f "$IV_BASE/target-order-v1/manifest.json"
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro "python scripts/probe_information_target_order.py --parent $IV_BASE/context-probe-v1 --output $IV_BASE/target-order-v1"
