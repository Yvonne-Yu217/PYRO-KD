#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
#SBATCH --dependency=afterany:63518
#SBATCH --kill-on-invalid-dep=yes
set -euo pipefail
BASE=/scratch/yy5919/pyro-occurrence-20261207
cd "$BASE/code-v1"
test "$(git rev-parse HEAD)" = "$(cat "$BASE/v1-source.sha")"
test "$(sha256sum "$BASE/reuse_semantic_embeddings_v1.py" | cut -d' ' -f1)" = d95eef45c53d6244d99aa5e91eeb91fc2937ff39e78fcc8caba56822eb4885b1
source hpc/config.sh
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''
in_env ro "PYTHONPATH=$BASE/code-v1 python - <<'PYCODE'
from pathlib import Path
import sys
base=Path('/scratch/yy5919/pyro-occurrence-20261207')
sys.path.insert(0,str(base))
from reuse_semantic_embeddings_v1 import reuse
from scripts.run_semantic_matrix import matrix_select,export_qa
from scripts.audit_selection_mechanisms import audit
old=Path('/scratch/yy5919/pyro-full-matrix-20261205')
for dataset in ['ego-heldout','video-mme']:
 root=base/'results-v1'/dataset
 reuse(old/'results-v2'/dataset,root,old/'code-v2',root/'embedding-reuse.json')
 matrix_select(root)
 audit(root,root/'mechanism-audit')
 export_qa(root)
 print(dataset,'CACHED_SELECTION_COMPLETE',flush=True)
PYCODE"
