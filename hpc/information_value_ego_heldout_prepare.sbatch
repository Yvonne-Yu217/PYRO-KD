#!/bin/bash
#SBATCH --job-name=pyro-iv-ego-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/code-label-free
test "$(git rev-parse HEAD)" = a5df5889e53cf853ff66f77706bf49a50d080817
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4
source hpc/config.sh
in_env ro 'python scripts/run_information_value.py --config /scratch/yy5919/pyro-information-value-20261203/configs/egoschema-heldout-v6.toml --output /scratch/yy5919/pyro-information-value-20261203/ego-heldout-v6 --stage prepare --qa'
