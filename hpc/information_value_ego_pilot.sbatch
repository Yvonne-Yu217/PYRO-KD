#!/bin/bash
#SBATCH --job-name=pyro-iv-ego-pilot
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/code-v5
test "$(git rev-parse HEAD)" = 5c4654247af6d9bea5064867a1bb0f0ac4420ec6
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
IV_ROOT=/scratch/yy5919/pyro-information-value-20261203/ego-pilot-v5
IV_MODEL=/home/yy5919/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5
in_env ro "python scripts/run_information_value.py --config configs/experiments/information_value_egoschema_pilot.toml --output $IV_ROOT --stage facts --qa"
in_env ro "python scripts/run_information_value.py --config configs/experiments/information_value_egoschema_pilot.toml --output $IV_ROOT --stage select --qa"
in_env ro "python scripts/export_information_value_qa.py --root $IV_ROOT --questions /scratch/yy5919/pyro-kd-derived/moments/egoschema_U_pilot_qa_exploratory.jsonl --cache-dir /scratch/yy5919/pyro-kd-derived/cache/egoschema --output $IV_ROOT/qa-inputs"
for condition in U-matched V-flat V-hierarchical; do
  in_env ro "python scripts/run_qa_vlm.py --input $IV_ROOT/qa-inputs/$condition.jsonl --output $IV_ROOT/qa-predictions/$condition.jsonl --model $IV_MODEL --max-side 768 --max-new-tokens 16 --dry-run"
done
for condition in U-matched V-flat V-hierarchical; do
  in_env ro "python scripts/run_qa_vlm.py --input $IV_ROOT/qa-inputs/$condition.jsonl --output $IV_ROOT/qa-predictions/$condition.jsonl --model $IV_MODEL --max-side 768 --max-new-tokens 16"
done
# Labels are opened only after all inference is complete.
for condition in U-matched V-flat V-hierarchical; do
  in_env ro "CUDA_VISIBLE_DEVICES='' python scripts/evaluate_egoschema_qa.py --input $IV_ROOT/qa-predictions/$condition.jsonl --answers /scratch/yy5919/pyro-kd-derived/datasets/egoschema/subset_answers.json --split pilot --output $IV_ROOT/qa-evaluation/$condition.json"
done
