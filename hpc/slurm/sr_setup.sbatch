#!/bin/bash
# One-time CPU setup for the soundtrack-residual experiments, entirely under the submitter's scratch:
# container overlay + packages (hpc/setup_env.sh), pinned Qwen2.5-VL-7B weights, the CLIP concept bank,
# and the unit tests. Submit from the repo checkout:
#   sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 hpc/slurm/sr_setup.sbatch
#SBATCH --job-name=sr-setup
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G   # n2c48m24 nodes have ~24 GB
#SBATCH --time=02:00:00
#SBATCH --output=logs/sr-setup-%j.out
set -euo pipefail
# Jobs submitted from an OOD Jupyter terminal inherit its active Python env (e.g. /share/apps/pyenv/py3.9);
# inside the container, conda would then try to install into that read-only env. Start clean.
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^CONDA_PREFIX_[0-9]+'); do unset "$v"; done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env"
export HF_HOME="$SR_ROOT/hf_cache"
cd "$SR_ROOT/PYRO-KD"
echo "commit $(git rev-parse HEAD)"
bash hpc/setup_env.sh
source hpc/config.sh
export HF_HUB_OFFLINE=0
QWEN_REV=cc594898137f460bfe9f0759e9844b3ce807cfb5   # the snapshot used by the Revision 1.5 runs
in_env ro "hf download Qwen/Qwen2.5-VL-7B-Instruct --revision $QWEN_REV"
in_env rw "pip install -q pytest"
in_env ro "python scripts/build_sr_concept_bank.py --out $SR_ROOT/sr_concept_bank.npz"
in_env ro "pip list 2>/dev/null | grep -iE '^(torch|transformers|open.clip|numpy|accelerate|faster-whisper) ' ; python --version"
in_env ro "python -m unittest discover -s tests 2>&1 | tail -5"
echo "SETUP_OK"
