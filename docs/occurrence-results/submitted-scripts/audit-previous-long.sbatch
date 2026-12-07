#!/bin/bash
#SBATCH --job-name=pyro-prior-audit
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-full-matrix-20261205/code-v2
test "$(git rev-parse HEAD)" = ece342881b042b609c1677fc7c37193b950a355f
test "$(git -C /scratch/yy5919/pyro-occurrence-20261207/code-v1 rev-parse HEAD)" = 068d670cdc3bc0ef0081809b83387e55dbedb095
source hpc/config.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=''
in_env ro "python - <<'PYCODE'
from scripts import run_semantic_matrix
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('occurrence_audit','/scratch/yy5919/pyro-occurrence-20261207/code-v1/scripts/audit_selection_mechanisms.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
mod.audit(Path('/scratch/yy5919/pyro-full-matrix-20261205/results-v2/video-mme'),Path('/scratch/yy5919/pyro-occurrence-20261207/previous-matrix-audit/video-mme'))
print('AUDIT_COMPLETE')
PYCODE"
