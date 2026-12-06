#!/bin/bash
#SBATCH --job-name=pyro-semantic-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
FM_BASE=/scratch/yy5919/pyro-full-matrix-20261205
cd "$FM_BASE/code-v2"
test "$(git rev-parse HEAD)" = "$(cat "$FM_BASE/v2-source.sha")"
source hpc/config.sh
export HF_HUB_OFFLINE=0 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
in_env ro "python scripts/run_semantic_suite.py prepare --base $FM_BASE/results-v2 --datasets ${FM_DATASETS:-reframed-dev ego-pilot}"
