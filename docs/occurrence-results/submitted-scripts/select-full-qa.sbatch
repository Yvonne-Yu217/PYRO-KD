#!/bin/bash
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
#SBATCH --dependency=afterok:63480
#SBATCH --kill-on-invalid-dep=yes
set -euo pipefail
BASE=/scratch/yy5919/pyro-occurrence-20261207
cd "$BASE/code-v1"
test "$(git rev-parse HEAD)" = "$(cat "$BASE/v1-source.sha")"
source hpc/config.sh
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
in_env ro "python - <<'PYCODE'
from pathlib import Path
from scripts.run_semantic_matrix import REPO,read,embed,matrix_select,export_qa
from scripts.audit_selection_mechanisms import audit
base=Path('/scratch/yy5919/pyro-occurrence-20261207/results-v1')
for dataset in ['ego-heldout','video-mme']:
 root=base/dataset
 embed(root,Path(read(base/'encoder.json')['path']))
 matrix_select(root)
 audit(root,root/'mechanism-audit')
 export_qa(root)
 print(dataset,'SELECTION_COMPLETE',flush=True)
PYCODE"
