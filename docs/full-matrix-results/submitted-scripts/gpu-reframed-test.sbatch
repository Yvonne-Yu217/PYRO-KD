#!/bin/bash
#SBATCH --job-name=pyro-semantic-matrix
#SBATCH --dependency=afterok:59541
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
export FM_DATASETS=reframed-test
FM_BASE=/scratch/yy5919/pyro-full-matrix-20261205
cd "$FM_BASE/code-v2"
test "$(git rev-parse HEAD)" = "$(cat "$FM_BASE/v2-source.sha")"
source hpc/config.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro "python scripts/run_semantic_suite.py gpu --base $FM_BASE/results-v2 --datasets ${FM_DATASETS:-reframed-dev ego-pilot}"
