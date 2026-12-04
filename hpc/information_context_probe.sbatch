#!/bin/bash
#SBATCH --job-name=pyro-iv-context-probe
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
# Add afterok dependencies on successful preparation and the first QA matrix.
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
cd "$IV_BASE/code-context-probe-v1"
test "$(git rev-parse HEAD)" = "$(cat "$IV_BASE/context-probe-v1-source.sha")"
test -f "$IV_BASE/context-probe-v1/manifest.json"
test -f "$IV_BASE/context-probe-v1/contact-sheets.json"
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro "python scripts/probe_information_context.py --root $IV_BASE/dev-v5 --output $IV_BASE/context-probe-v1"
