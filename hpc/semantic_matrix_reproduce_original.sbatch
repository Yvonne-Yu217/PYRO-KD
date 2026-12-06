#!/bin/bash
#SBATCH --job-name=pyro-original-reproduce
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
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
in_env ro "python scripts/reproduce_revision15_tables.py --completion-manifest docs/verification/revision15-completion.json --output-root $FM_BASE/reproduced-original-v1"
