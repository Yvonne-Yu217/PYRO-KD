#!/bin/bash
#SBATCH --job-name=pyro-iv-target-order-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
cd "$IV_BASE/code-target-order-v1"
test "$(git rev-parse HEAD)" = "$(cat "$IV_BASE/target-order-v1-source.sha")"
export PYTHONUNBUFFERED=1
source hpc/config.sh
in_env ro "python scripts/probe_information_target_order.py --parent $IV_BASE/context-probe-v1 --output $IV_BASE/target-order-v1 --prepare-only"
