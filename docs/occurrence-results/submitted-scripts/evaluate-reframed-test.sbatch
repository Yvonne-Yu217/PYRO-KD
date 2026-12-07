#!/bin/bash
#SBATCH --job-name=pyro-occurrence-evaluate
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
#SBATCH --dependency=afterok:63526
#SBATCH --kill-on-invalid-dep=yes
set -euo pipefail
export FM_DATASETS=reframed-test
FM_BASE=/scratch/yy5919/pyro-occurrence-20261207
cd "$FM_BASE/code-v1"
test "$(git rev-parse HEAD)" = "$(cat "$FM_BASE/v1-source.sha")"
source hpc/config.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
in_env ro "python scripts/run_semantic_suite.py evaluate --config configs/occurrence_matrix.json --base $FM_BASE/results-v1 --datasets ${FM_DATASETS:-reframed-dev ego-pilot}"
