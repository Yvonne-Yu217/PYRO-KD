#!/bin/bash
#SBATCH --job-name=pyro-iv-test-text
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/code-v5
test "$(git rev-parse HEAD)" = 5c4654247af6d9bea5064867a1bb0f0ac4420ec6
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
source hpc/config.sh
IV_ROOT=/scratch/yy5919/pyro-information-value-20261203/test-v5
for prior in P0 P1; do
  test ! -e "$IV_ROOT-analysis/captions-$prior-bertscore.json"
  in_env ro "python scripts/evaluate_information_captions.py --config configs/experiments/information_value_reframed_test.toml --root $IV_ROOT --input $IV_ROOT-final-$prior/final.jsonl --output $IV_ROOT-analysis/captions-$prior-bertscore.json --bertscore"
done
