#!/bin/bash
#SBATCH --job-name=pyro-iv-fixed-budget-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
cd "$IV_BASE/code-fixed-budget-v3"
test "$(git rev-parse HEAD)" = "$(cat "$IV_BASE/fixed-budget-v3-source.sha")"
export PYTHONUNBUFFERED=1
source hpc/config.sh
in_env ro "python scripts/prepare_information_fixed_budget.py --source $IV_BASE/ego-pilot-v5 --output $IV_BASE/fixed-budget-ego-pilot-v3 --cache-dir /scratch/yy5919/pyro-kd-derived/cache/egoschema --reference-check --coverage-first"
in_env ro "python scripts/prepare_information_fixed_budget.py --source $IV_BASE/long-qa-v7 --output $IV_BASE/fixed-budget-long-v3 --cache-dir /scratch/yy5919/pyro-kd-derived/cache/video-mme-pr22-bridge-v1 --coverage-first"
