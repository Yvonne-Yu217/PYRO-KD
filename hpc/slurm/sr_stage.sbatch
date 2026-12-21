#!/bin/bash
# One scripts/run_experiment.py invocation (or any command) in the soundtrack-residual env under $SR_ROOT.
# Same clean-environment preamble as the other sr_* jobs; inputs default to the rebuilt REFRAMED caches.
#   CPU: sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 --cpus-per-task=8 --mem=20G \
#          hpc/slurm/sr_stage.sbatch python scripts/run_experiment.py --config <toml> --stage selector-only
#   GPU: sbatch --account=csci_ga_2271-2026fa --partition=c12m85-a100-1 --gres=gpu:1 \
#          hpc/slurm/sr_stage.sbatch python scripts/run_experiment.py --config <toml> --stage generate
# Override PYRO_CACHE for the test bridge; everything else is fixed per $SR_ROOT.
#SBATCH --job-name=sr-stage
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sr-stage-%j.out
set -euo pipefail
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^CONDA_PREFIX_[0-9]+'); do unset "$v"; done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache" HF_HUB_OFFLINE=1
# transformers >= 5.2x swaps layers for Hugging Face Hub kernels by default and fetches them at load time,
# which fails offline (job 56404). Keep the plain PyTorch path the configs ask for (attn_impl = "sdpa").
export USE_HUB_KERNELS=NO
export REFRAMED_ROOT="$SR_ROOT/datasets/reframed"
export PYRO_CACHE="${PYRO_CACHE:-$SR_ROOT/cache/reframed-dev-bridge}"
export PYRO_OUTPUTS="$SR_ROOT/outputs"
export QWEN25_VL_7B="$HF_HOME/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
export SR_CONCEPT_BANK="$SR_ROOT/sr_concept_bank.npz"
cd "$SR_ROOT/PYRO-KD"
mkdir -p logs "$PYRO_OUTPUTS"
echo "[job] ${SLURM_JOB_ID:-local} on $(hostname) | commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
echo "[job] cache $PYRO_CACHE | outputs $PYRO_OUTPUTS | $*"
source hpc/config.sh
SMI_PID=""
if command -v nvidia-smi >/dev/null 2>&1 && [ -e /dev/nvidia0 ]; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 > "logs/gpu-${SLURM_JOB_ID:-local}.csv" &
  SMI_PID=$!
  in_env ro "python -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"available\", torch.cuda.is_available()); assert torch.cuda.is_available()'"
fi
trap '[ -n "$SMI_PID" ] && kill $SMI_PID 2>/dev/null || true' EXIT
CMD=$(printf '%q ' "$@")
in_env ro "cd '$SR_ROOT/PYRO-KD' && $CMD"
echo "[job] done"
