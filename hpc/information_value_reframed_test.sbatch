#!/bin/bash
#SBATCH --job-name=pyro-iv-reframed-test
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/code-v5
test "$(git rev-parse HEAD)" = 5c4654247af6d9bea5064867a1bb0f0ac4420ec6
export PYTHONUNBUFFERED=1
source hpc/config.sh
# Freeze must be written after development inspection and before test inference.
in_env ro 'python - <<"PY"
import hashlib,json
from pathlib import Path
root=Path("/scratch/yy5919/pyro-information-value-20261203")
freeze=json.loads((root/"freeze-v5.json").read_text())
assert freeze["status"]=="frozen"
assert freeze["model_git_sha"]=="5c4654247af6d9bea5064867a1bb0f0ac4420ec6"
assert freeze["test_prepared_sha256"]==hashlib.sha256((root/"test-v5/prepared.json").read_bytes()).hexdigest()
assert freeze["revision_audit_sha256"]==hashlib.sha256((root/"dev-v5-analysis/revision-audit.json").read_bytes()).hexdigest()
assert json.loads((root/"dev-v5-analysis/revision-audit.json").read_text())["passed"]
print("Frozen inputs and development audit verified")
PY'
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro 'python scripts/run_information_value.py --config configs/experiments/information_value_reframed_test.toml --output /scratch/yy5919/pyro-information-value-20261203/test-v5 --stage dev'
