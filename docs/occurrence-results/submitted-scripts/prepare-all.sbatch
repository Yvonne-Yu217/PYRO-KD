#!/bin/bash
#SBATCH --job-name=pyro-occurrence-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
export FM_DATASETS="reframed-dev ego-pilot reframed-test ego-heldout video-mme"
FM_BASE=/scratch/yy5919/pyro-occurrence-20261207
cd "$FM_BASE/code-v1"
test "$(git rev-parse HEAD)" = "$(cat "$FM_BASE/v1-source.sha")"
source hpc/config.sh
export HF_HUB_OFFLINE=0 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
in_env ro "python -m unittest tests.test_occurrence_information tests.test_occurrence_matrix tests.test_semantic_information tests.test_semantic_matrix tests.test_semantic_report"
in_env ro "python scripts/run_semantic_suite.py prepare --config configs/occurrence_matrix.json --base $FM_BASE/results-v1 --datasets ${FM_DATASETS:-reframed-dev ego-pilot}"
