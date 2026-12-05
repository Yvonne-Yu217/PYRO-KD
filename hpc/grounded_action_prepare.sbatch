#!/bin/bash
#SBATCH --job-name=pyro-grounded-action-prepare
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
GA_BASE=/scratch/yy5919/pyro-grounded-actions-20261205
GA_PARENT=/scratch/yy5919/pyro-information-value-20261203/context-probe-v1
cd "$GA_BASE/code-v1"
test "$(git rev-parse HEAD)" = "$(cat "$GA_BASE/v1-source.sha")"
export PYTHONUNBUFFERED=1
source hpc/config.sh
in_env ro "python scripts/probe_grounded_actions.py --parent $GA_PARENT --output $GA_BASE/probe-v1 --prepare-only"
