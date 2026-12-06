#!/bin/bash
#SBATCH --job-name=pyro-semantic-evaluate
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
FM_BASE=/scratch/yy5919/pyro-full-matrix-20261205
cd "$FM_BASE/code-v1"
test "$(git rev-parse HEAD)" = "$(cat "$FM_BASE/v1-source.sha")"
source hpc/config.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
in_env ro "python scripts/run_semantic_suite.py evaluate --base $FM_BASE/results-v1 --datasets ${FM_DATASETS:-reframed-dev ego-pilot}"
