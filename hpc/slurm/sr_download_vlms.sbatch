#!/bin/bash
# Download the sweep's candidate VLMs into $SR_ROOT/hf_cache (CPU node, network on) and record the exact
# revisions in $SR_ROOT/reports/sweep/vlm-downloads.json. Resumable: finished files are skipped.
#   sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 hpc/slurm/sr_download_vlms.sbatch
#SBATCH --job-name=sr-vlm-dl
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/sr-vlm-dl-%j.out
set -euo pipefail
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^CONDA_PREFIX_[0-9]+'); do unset "$v"; done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache" HF_HUB_OFFLINE=0 HF_HUB_ENABLE_HF_TRANSFER=1
cd "$SR_ROOT/PYRO-KD"
source hpc/config.sh
mkdir -p "$SR_ROOT/reports/sweep" logs
df -h "$SR_ROOT" || true
in_env ro "python - <<'PY'
import json, time
from huggingface_hub import snapshot_download, HfApi
repos = ['Qwen/Qwen3-VL-8B-Instruct', 'OpenGVLab/InternVL3_5-8B-HF', 'Qwen/Qwen3-VL-30B-A3B-Instruct']
out = '$SR_ROOT/reports/sweep/vlm-downloads.json'
records = []
for repo in repos:
    t0 = time.time()
    try:
        info = HfApi().model_info(repo)
        path = snapshot_download(repo, revision=info.sha,
                                 allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', '*.py', 'tokenizer*'])
        records.append({'repo': repo, 'revision': info.sha, 'path': path, 'seconds': round(time.time() - t0)})
        print('OK', repo, info.sha, path, flush=True)
    except Exception as exc:
        records.append({'repo': repo, 'error': repr(exc)[:500]})
        print('FAILED', repo, exc, flush=True)
    json.dump(records, open(out, 'w'), indent=2)
assert all('error' not in r for r in records), 'a download failed'
PY"
du -sh "$HF_HOME"/hub/models--Qwen--Qwen3-VL-* "$HF_HOME"/hub/models--OpenGVLab--InternVL3_5-8B-HF 2>/dev/null || true
echo "DL_DONE"
