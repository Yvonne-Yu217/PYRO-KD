#!/bin/bash
#SBATCH --job-name=pyro-iv-context-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
cd "$IV_BASE/code-context-probe-v1"
test "$(git rev-parse HEAD)" = "$(cat "$IV_BASE/context-probe-v1-source.sha")"
export PYTHONUNBUFFERED=1
source hpc/config.sh
in_env ro "python scripts/probe_information_context.py --root $IV_BASE/dev-v5 --output $IV_BASE/context-probe-v1 --prepare-only"
