#!/bin/bash
#SBATCH --job-name=pyro-iv-fixed-budget-answer
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
IV_ROOT=$IV_BASE/fixed-budget-long-v3
IV_MODEL=/home/yy5919/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5
cd "$IV_BASE/code-fixed-budget-v3"
test "$(git rev-parse HEAD)" = b7ebbe5862614b6fae9a3944770c23f15d6beb69
export PYTHONUNBUFFERED=1
source hpc/config.sh
# Replace this placeholder only after the label-free geometry gate passes.
export IV_GEOMETRY_SHA=58a8134c765984e59fdb73004e3b53b71506c37dcb3a2c215523c4f02cfa7bae
export IV_PILOT_GEOMETRY_SHA=46dfd238476fda230781dac9476fcc6294ea6ed8198d90a64339fa39d4415a51
python3 - <<'PY'
import hashlib,json,os
from pathlib import Path
r=Path('/scratch/yy5919/pyro-information-value-20261203/fixed-budget-long-v3')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(r/'geometry.json')==os.environ['IV_GEOMETRY_SHA']
g=json.loads((r/'geometry.json').read_text())
assert g['geometry_gate'] and g['exact_k'] and g['export_deletions']==0 and g['coverage_first']
assert g['video_count']==12 and g['max_side']==224 and g['model']=='cc594898'
assert sha(r/'input-freeze.json')==g['input_freeze_sha256']
assert sha(r/'selection.json')==g['selection_sha256']
assert sha(r/'image-hashes.json')==g['image_hashes_sha256']
for name,value in g['qa_input_sha256'].items():assert sha(r/'qa-inputs'/(name+'.jsonl'))==value
for path,value in json.loads((r/'image-hashes.json').read_text()).items():assert sha(Path(path))==value,path
assert set(g['changed_conditions'])<=set(('V-flat','V-hierarchical','AV-flat','AV-hierarchical'))
p=r.parent/'fixed-budget-ego-pilot-v3'
assert sha(p/'geometry.json')==os.environ['IV_PILOT_GEOMETRY_SHA']
pg=json.loads((p/'geometry.json').read_text())
assert pg['geometry_gate'] and pg['exact_k'] and pg['export_deletions']==0 and pg['coverage_first']
assert pg['changed_conditions']==['V-hierarchical']
assert sha(p/'input-freeze.json')==pg['input_freeze_sha256']
assert sha(p/'selection.json')==pg['selection_sha256']
assert sha(p/'image-hashes.json')==pg['image_hashes_sha256']
for name,value in pg['qa_input_sha256'].items():assert sha(p/'qa-inputs'/(name+'.jsonl'))==value
for path,value in json.loads((p/'image-hashes.json').read_text()).items():assert sha(Path(path))==value,path
print('Frozen pilot and long geometry, all inputs and image bytes verified')
PY
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
IV_PILOT=$IV_BASE/fixed-budget-ego-pilot-v3
if ! in_env ro "python scripts/run_qa_vlm.py --input $IV_PILOT/qa-inputs/V-hierarchical.jsonl --output $IV_PILOT/qa-predictions/V-hierarchical.jsonl --model $IV_MODEL --max-side 768 --max-new-tokens 16"; then
  printf '%s\n' 'Pilot inference reports errors; retain and evaluate all outputs'
fi
if test ! -f "$IV_PILOT/qa-evaluation/V-hierarchical.json"; then
  in_env ro "CUDA_VISIBLE_DEVICES='' python scripts/evaluate_egoschema_qa.py --input $IV_PILOT/qa-predictions/V-hierarchical.jsonl --answers /scratch/yy5919/pyro-kd-derived/datasets/egoschema/subset_answers.json --split pilot --output $IV_PILOT/qa-evaluation/V-hierarchical.json"
fi
if ! python3 - <<'PYGATE'
import hashlib,json
from pathlib import Path
p=Path('/scratch/yy5919/pyro-information-value-20261203/fixed-budget-ego-pilot-v3')
e=p/'qa-evaluation/V-hierarchical.json';r=json.loads(e.read_text())
assert r['input_sha256']==hashlib.sha256((p/'qa-predictions/V-hierarchical.jsonl').read_bytes()).hexdigest()
passed=r['complete'] and r['expected']==10 and r['status_counts'].get('valid',0)==10 and r['correct']>=8
record={'passed':passed,'expected':10,'correct':r['correct'],'status_counts':r['status_counts'],'threshold_correct':8,'score_sha256':hashlib.sha256(e.read_bytes()).hexdigest()}
(p/'pilot-gate.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record));raise SystemExit(0 if passed else 1)
PYGATE
then
  printf '%s\n' 'Development gate failed; no long-video inference'
  exit 0
fi
IV_CHANGED=$(python3 -c 'import json; print(" ".join(json.load(open("/scratch/yy5919/pyro-information-value-20261203/fixed-budget-long-v3/geometry.json"))["changed_conditions"]))')
IV_FAILURE=0
for condition in $IV_CHANGED; do
  if ! in_env ro "python scripts/run_qa_vlm.py --input $IV_ROOT/qa-inputs/$condition.jsonl --output $IV_ROOT/qa-predictions/$condition.jsonl --model $IV_MODEL --max-side 224 --max-new-tokens 16"; then
    IV_FAILURE=1
  fi
done
# Retain failed answers; scoring checks complete membership and counts failures.
exit "$IV_FAILURE"
