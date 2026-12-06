#!/bin/bash
#SBATCH --job-name=pyro-original-reproduce
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
FM_BASE=/scratch/yy5919/pyro-full-matrix-20261205
cd "$FM_BASE/original-report-code"
test "$(git rev-parse HEAD)" = 0e8a0d3e280797060e84f62ed4fa342bc3b3aa37
source hpc/config.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
in_env ro "python scripts/reproduce_revision15_tables.py --completion-manifest $FM_BASE/relocated-completion.json --output-root $FM_BASE/reproduced-original-v3"
