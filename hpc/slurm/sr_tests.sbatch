#!/bin/bash
# Full unit-test suite inside the soundtrack-residual container environment (CPU).
#SBATCH --job-name=sr-tests
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache"
cd "$SR_ROOT/PYRO-KD"
echo "commit $(git rev-parse HEAD)"
source hpc/config.sh
in_env ro "python -m unittest discover -s tests" 2>&1 | grep -E "^(Ran|OK|FAILED|ERROR:|FAIL:)|Error" | head -60
