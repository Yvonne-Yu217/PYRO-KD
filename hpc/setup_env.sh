#!/bin/bash
# One-time environment setup on Cloud Bursting: Singularity overlay + Miniforge + packages.
#
# Run from the repo root on a CPU compute node (not the login/OOD node):
#   srun --account=csci_ga_2271-2026fa --partition=n2c48m24 --time=02:00:00 --pty /bin/bash
#   bash hpc/setup_env.sh
#
# Re-running is safe: it skips steps that are already done, and always upgrades
# the Python packages (useful when transformers adds model support).
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/config.sh

mkdir -p "$ENV_DIR" "$HF_HOME"

if [ ! -f "$OVERLAY" ]; then
  echo "[setup] copying overlay to $OVERLAY"
  cp -p "$OVERLAY_SRC" "$ENV_DIR/"
  gunzip "$OVERLAY.gz"
fi

echo "[setup] installing into overlay (takes ~10-20 min the first time)"
[ -n "$SIF" ] || { echo "No CUDA image found; set SIF in hpc/config.sh" >&2; exit 1; }
echo "[setup] image: $SIF"
singularity exec --overlay "$OVERLAY:rw" "$SIF" /bin/bash -c '
set -euo pipefail
if [ ! -d /ext3/miniforge3 ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p /ext3/miniforge3
  rm /tmp/miniforge.sh
fi
cat > /ext3/env.sh <<EOF
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:\$PATH
EOF
source /ext3/env.sh
# A shell with conda already active hands down CONDA_PREFIX, and conda then puts that
# environment back on PATH after installing. So name the target and the interpreter,
# and never let pip fall back to ~/.local.
export PYTHONNOUSERSITE=1
PY_BIN=/ext3/miniforge3/bin/python
# ffmpeg: frame/audio cache, yt-dlp merging, torchcodec
conda install -y -q -p /ext3/miniforge3 ffmpeg pip
$PY_BIN -m pip install -q --upgrade torch torchvision
# Project dependencies (mirrors pyproject.toml). Not `pip install -e .`: packages under
# src/ are named datasets/utils/..., which would shadow Hugging Face `datasets`.
# opencv-python-headless: the container has no libGL for the GUI build.
$PY_BIN -m pip install -q --upgrade tqdm torchmetrics opencv-python-headless librosa silero-vad \
  scenedetect open-clip-torch bert-score sentence-transformers cryptography
$PY_BIN -m pip install -q --upgrade transformers accelerate pillow "huggingface_hub[cli]" hf_transfer torchcodec bitsandbytes yt-dlp
# Audio-cue streams (VAD-gated Whisper; AST/CLAP come with transformers) and audio I/O.
$PY_BIN -m pip install -q --upgrade faster-whisper soundfile scipy
$PY_BIN - <<PY
import sys, torch, transformers
assert sys.prefix == "/ext3/miniforge3", sys.prefix
print("torch", torch.__version__, "| transformers", transformers.__version__)
print("Muse Glimmer support:", hasattr(transformers, "AutoModelForMultimodalLM"))
PY
'
echo "[setup] done. Next: bash hpc/download_models.sh"
