#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
#SBATCH --dependency=afterok:63660
#SBATCH --kill-on-invalid-dep=yes
set -euo pipefail
BASE=/scratch/yy5919/pyro-occurrence-20261207
cd "$BASE/code-v1"
test "$(git rev-parse HEAD)" = "$(cat "$BASE/v1-source.sha")"
source hpc/config.sh
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''
in_env ro "python - <<'PYCODE'
from pathlib import Path
from scripts.run_semantic_matrix import REPO,read,verify
from scripts.run_semantic_suite import answer_qa,evaluate_qa
from scripts.prepare_information_fixed_budget import rows
from scripts.report_semantic_matrix import report
from src.generation.outputs import settled_ids
cfg=read(REPO/'configs/occurrence_matrix.json')
for dataset in ['ego-heldout','video-mme']:
 root=Path('/scratch/yy5919/pyro-occurrence-20261207/results-v1')/dataset
 verify(root);manifest=read(root/'qa-export.json')
 for name in manifest['conditions']:
  ip=root/'qa-inputs'/(name+'.jsonl');op=root/'qa-predictions'/(name+'.jsonl')
  done,_=settled_ids(rows(op),16,0.)
  if {r['id'] for r in rows(ip)}-done: raise ValueError('unfinished GPU answers: '+name)
 answer_qa(root,cfg['datasets'][dataset],cfg['model'])
 evaluate_qa(root,cfg['datasets'][dataset])
 report(root,dataset,REPO/'configs/occurrence_matrix.json')
PYCODE"
