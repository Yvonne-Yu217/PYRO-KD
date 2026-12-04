#!/bin/bash
#SBATCH --job-name=pyro-iv-ego-heldout
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/code-label-free
test "$(git rev-parse HEAD)" = a5df5889e53cf853ff66f77706bf49a50d080817
export PYTHONUNBUFFERED=1
source hpc/config.sh
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
IV_ROOT=$IV_BASE/ego-heldout-v6
IV_CONFIG=$IV_BASE/configs/egoschema-heldout-v6.toml
IV_QUESTIONS=/scratch/yy5919/pyro-kd-derived/moments/egoschema-heldout-U-v1.jsonl
IV_MODEL=/home/yy5919/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5
# The development review must bind all held-out inputs before inference.
in_env ro 'python - <<"PY"
import hashlib,json
from pathlib import Path
from src.generation.qa import reject_labels
base=Path("/scratch/yy5919/pyro-information-value-20261203")
f=json.loads((base/"freeze-ego-v6.json").read_text())
assert f["status"]=="frozen"
assert f["model_git_sha"]=="a5df5889e53cf853ff66f77706bf49a50d080817"
for path,expected in f["input_sha256"].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,path
prepared=json.loads((base/"ego-heldout-v6/prepared.json").read_text())
assert prepared["qa"] and len(prepared["videos"])==490
reject_labels(prepared)
print("Frozen label-free held-out inputs verified")
PY'
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro "python scripts/run_information_value.py --config $IV_CONFIG --output $IV_ROOT --stage facts --qa"
in_env ro "python scripts/run_information_value.py --config $IV_CONFIG --output $IV_ROOT --stage select --qa"
if test ! -d "$IV_ROOT/qa-inputs"; then
  in_env ro "python scripts/export_information_value_qa.py --root $IV_ROOT --questions $IV_QUESTIONS --cache-dir /scratch/yy5919/pyro-kd-derived/cache/egoschema --output $IV_ROOT/qa-inputs"
fi
# Audit existing exports as well, so interruption never silently rebinds inputs.
in_env ro 'python - <<"PY"
import hashlib,json
from pathlib import Path
from src.generation.qa import reject_labels
root=Path("/scratch/yy5919/pyro-information-value-20261203/ego-heldout-v6")
questions=Path("/scratch/yy5919/pyro-kd-derived/moments/egoschema-heldout-U-v1.jsonl")
expected={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (questions,root/"selection.json")}
ids={json.loads(line)["id"] for line in questions.read_text().splitlines()}
for name in ["U-matched","V-flat","V-hierarchical"]:
    rows=[json.loads(line) for line in (root/"qa-inputs"/(name+".jsonl")).read_text().splitlines()]
    assert len(rows)==490 and {r["id"] for r in rows}==ids
    for row in rows:
        reject_labels(row)
        assert row["source_sha256"]==expected and row["selector"]==name
        assert len(row["frames"])==4*row["k_realized"] and row["k_realized"]>0
print("All three exports bound to frozen questions and actual selections")
PY'
for condition in U-matched V-flat V-hierarchical; do
  in_env ro "python scripts/run_qa_vlm.py --input $IV_ROOT/qa-inputs/$condition.jsonl --output $IV_ROOT/qa-predictions/$condition.jsonl --model $IV_MODEL --max-side 768 --max-new-tokens 16"
done
# Labels are opened after every condition finishes inference. Existing scores
# are retained on resume; the paired reporter checks prediction-file hashes.
for condition in U-matched V-flat V-hierarchical; do
  if test ! -f "$IV_ROOT/qa-evaluation/$condition.json"; then
    in_env ro "CUDA_VISIBLE_DEVICES='' python scripts/evaluate_egoschema_qa.py --input $IV_ROOT/qa-predictions/$condition.jsonl --answers /scratch/yy5919/pyro-kd-derived/datasets/egoschema/subset_answers.json --split heldout --output $IV_ROOT/qa-evaluation/$condition.json"
  fi
done
cd "$IV_BASE/analysis-v5"
test "$(git rev-parse --short=7 HEAD)" = 9e6017c
in_env ro "CUDA_VISIBLE_DEVICES='' python scripts/report_information_qa.py --root $IV_ROOT --output $IV_ROOT/qa-paired.json"
