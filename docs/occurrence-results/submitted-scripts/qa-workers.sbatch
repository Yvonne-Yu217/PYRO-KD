#!/bin/bash
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-8%6
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=batch-%A_%a.out
#SBATCH --error=batch-%A_%a.err
#SBATCH --dependency=afterok:63518:63483
#SBATCH --kill-on-invalid-dep=yes
set -euo pipefail
BASE=/scratch/yy5919/pyro-occurrence-20261207
cd "$BASE/code-v1"
test "$(git rev-parse HEAD)" = "$(cat "$BASE/v1-source.sha")"
source hpc/config.sh
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
in_env ro "python - <<'PYCODE'
import os,json
from pathlib import Path
from scripts.run_semantic_matrix import REPO,read,verify,sha
from scripts.run_semantic_suite import run
from scripts.prepare_information_fixed_budget import rows
from src.generation.outputs import split_rows
assign=[{'dataset': 'ego-heldout', 'conditions': ['V-coverage-flat']}, {'dataset': 'ego-heldout', 'conditions': ['V-coverage-hierarchical']}, {'dataset': 'ego-heldout', 'conditions': ['V-occurrence-flat']}, {'dataset': 'ego-heldout', 'conditions': ['V-occurrence-hierarchical']}, {'dataset': 'ego-heldout', 'conditions': ['V-weighted-occurrence-flat']}, {'dataset': 'ego-heldout', 'conditions': ['V-weighted-occurrence-hierarchical']}, {'dataset': 'video-mme', 'conditions': ['V-coverage-flat', 'V-coverage-hierarchical', 'V-occurrence-flat', 'V-occurrence-hierarchical']}, {'dataset': 'video-mme', 'conditions': ['V-weighted-occurrence-flat', 'V-weighted-occurrence-hierarchical', 'AV-coverage-flat', 'AV-coverage-hierarchical']}, {'dataset': 'video-mme', 'conditions': ['AV-occurrence-flat', 'AV-occurrence-hierarchical', 'AV-weighted-occurrence-flat', 'AV-weighted-occurrence-hierarchical']}]
entry=assign[int(os.environ['SLURM_ARRAY_TASK_ID'])]
cfg=read(REPO/'configs/occurrence_matrix.json');settings=cfg['datasets'][entry['dataset']]
root=Path('/scratch/yy5919/pyro-occurrence-20261207/results-v1')/entry['dataset']
verify(root);manifest=read(root/'qa-export.json')
for name in entry['conditions']:
 ip=root/'qa-inputs'/(name+'.jsonl');op=root/'qa-predictions'/(name+'.jsonl')
 assert sha(ip)==manifest['input_sha256'][name]
 run('run_qa_vlm.py','--input',ip,'--output',op,'--model',cfg['model'],'--max-side',settings['max_side'],'--max-new-tokens',16,allowed=(0,1))
 final,_=split_rows(rows(op));expected={r['id'] for r in rows(ip)}
 assert len(final)==settings['questions'] and {r['id'] for r in final}==expected
 print(json.dumps({'dataset':entry['dataset'],'condition':name,'settled':len(final)}),flush=True)
PYCODE"
