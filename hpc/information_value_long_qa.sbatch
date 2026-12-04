#!/bin/bash
#SBATCH --job-name=pyro-iv-long-qa
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
IV_ROOT=$IV_BASE/long-qa-v7
IV_QUESTIONS=/scratch/yy5919/pyro-kd-derived/moments/video-mme-long-U-none-v1.jsonl
IV_MODEL=/home/yy5919/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5
cd "$IV_BASE/code-long-v7"
test "$(git rev-parse HEAD)" = ea536006d2ce71a3308ff5085084fdd598d1183d
export PYTHONUNBUFFERED=1
source hpc/config.sh
in_env ro 'python - <<"PY"
import hashlib,json,sys
from pathlib import Path
base=Path("/scratch/yy5919/pyro-information-value-20261203")
sys.path.insert(0,str(base/"analysis-long-v8"))
from scripts.audit_information_qa_candidates import audit
f=json.loads((base/"freeze-long-v7.json").read_text())
assert f["status"]=="frozen"
assert f["model_git_sha"]=="ea536006d2ce71a3308ff5085084fdd598d1183d"
assert f["qa_export_report_git_sha"]=="3386d4a1d389480005605b63995c7e6a47435652"
for path,expected in f["input_sha256"].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,path
prepared=json.loads((base/"long-qa-v7/prepared.json").read_text())
assert prepared["qa"] and prepared["audio_qa"] and len(prepared["videos"])==12
audit(prepared)
print("Frozen audio-bearing QA inputs verified")
PY'
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
for stage in facts select; do
  in_env ro "python scripts/run_information_value.py --config configs/experiments/information_value_video_mme.toml --output $IV_ROOT --stage $stage --qa --audio-qa"
done
cd "$IV_BASE/analysis-long-v8"
test "$(git rev-parse HEAD)" = 3386d4a1d389480005605b63995c7e6a47435652
if test ! -d "$IV_ROOT/qa-inputs"; then
  in_env ro "python scripts/export_information_value_qa.py --root $IV_ROOT --questions $IV_QUESTIONS --cache-dir /scratch/yy5919/pyro-kd-derived/cache/video-mme-pr22-bridge-v1 --output $IV_ROOT/qa-inputs --conditions V-flat V-hierarchical AV-flat AV-hierarchical A_cue-shared AV_v2-shared"
fi
in_env ro 'python - <<"PY"
import hashlib,json
from pathlib import Path
from scripts.export_information_value_qa import frozen_question_provenance
from scripts.report_information_long_qa import CONDITIONS
from src.generation.qa import reject_labels
r=Path("/scratch/yy5919/pyro-information-value-20261203/long-qa-v7")
q=Path("/scratch/yy5919/pyro-kd-derived/moments/video-mme-long-U-none-v1.jsonl")
questions={x["id"]:x for x in map(json.loads,q.read_text().splitlines())}
expected={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (q,r/"selection.json")}
for name in CONDITIONS:
    rows=list(map(json.loads,(r/"qa-inputs"/(name+".jsonl")).read_text().splitlines()))
    assert len(rows)==36 and {x["id"] for x in rows}==set(questions)
    for row in rows:
        reject_labels(row)
        assert row["source_sha256"]=={**frozen_question_provenance(questions[row["id"]]),**expected}
        assert row["selector"]==name and row["audio_context"]=="none"
        assert len(row["frames"])==4*row["k_realized"] and 0<row["k_realized"]<=questions[row["id"]]["k_realized"]
print("Seven exports verified against frozen question provenance")
PY'
for condition in U-matched V-flat V-hierarchical AV-flat AV-hierarchical A_cue-shared AV_v2-shared; do
  in_env ro "python scripts/run_qa_vlm.py --input $IV_ROOT/qa-inputs/$condition.jsonl --output $IV_ROOT/qa-predictions/$condition.jsonl --model $IV_MODEL --max-side 224 --max-new-tokens 16"
done
for condition in U-matched V-flat V-hierarchical AV-flat AV-hierarchical A_cue-shared AV_v2-shared; do
  if test ! -f "$IV_ROOT/qa-evaluation/$condition.json"; then
    in_env ro "CUDA_VISIBLE_DEVICES='' python scripts/evaluate_video_mme_qa.py --input $IV_ROOT/qa-predictions/$condition.jsonl --annotations /scratch/yy5919/pyro-kd-derived/video-mme/annotations.parquet --output $IV_ROOT/qa-evaluation/$condition.json"
  fi
done
in_env ro "CUDA_VISIBLE_DEVICES='' python scripts/report_information_long_qa.py --root $IV_ROOT --output $IV_ROOT/qa-paired.json"
