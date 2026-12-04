#!/bin/bash
# Rebuild the REFRAMED dev (10) and frozen test (30) inputs under the submitter's scratch, CPU only,
# with the same scripts and pinned models as the team's "pr22-bridge" caches:
#   media (2 fps frames + WAV) -> Silero VAD -> Whisper small.en words -> AST/CLAP tracks -> onsets
#   -> CLIP frame features -> bridged speech cues (min-silence 5, silence-scale 30) -> audio_cues.json
# Membership comes from configs/reframed_splits.json and is checked before any download.
#   sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 hpc/slurm/sr_prepare_reframed.sbatch
#   (add --export=ALL,SR_ONLY_CUES=1 to redo only the speech cues and bridges)
#SBATCH --job-name=sr-prep
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --output=logs/sr-prep-%j.out
set -euo pipefail
# Jobs submitted from an OOD Jupyter terminal inherit its active Python env (e.g. /share/apps/pyenv/py3.9);
# inside the container, conda would then try to install into that read-only env. Start clean.
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^CONDA_PREFIX_[0-9]+'); do unset "$v"; done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache"
cd "$SR_ROOT/PYRO-KD"
echo "commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
source hpc/config.sh
export HF_HUB_OFFLINE=0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
DATA="$SR_ROOT/datasets/reframed"
CACHE="$SR_ROOT/cache/reframed"
REP="$SR_ROOT/reports"
mkdir -p "$DATA" "$CACHE" "$REP"

step() { echo "=== $(date -Is) $*"; }

# SR_ONLY_CUES=1 reruns only the last step (speech cues + bridge) on finished caches.
if [ "${SR_ONLY_CUES:-0}" != 1 ]; then
step "metadata and membership check"
in_env ro "python scripts/prepare_reframed.py --data-dir $DATA --cache-dir $CACHE --splits-out $REP/reframed_splits.regenerated.json"
in_env ro "python - <<'PY'
import json
frozen = json.load(open('configs/reframed_splits.json'))
regen = json.load(open('$REP/reframed_splits.regenerated.json'))
f_dev = [c['video_id'] for c in frozen['clips']]; r_dev = [c['video_id'] for c in regen['clips']]
assert f_dev == r_dev, ('dev membership differs', f_dev, r_dev)
assert frozen['test']['video_ids'] == regen['test']['video_ids'], 'test membership differs'
assert frozen['k_rule'] == regen['k_rule'], 'k rule differs'
print('membership identical: dev', len(f_dev), 'test', len(frozen['test']['video_ids']))
PY"

step "download + preprocess (dev and test)"
set +e
in_env ro "python scripts/prepare_reframed.py --data-dir $DATA --cache-dir $CACHE --splits-out $REP/reframed_splits.regenerated.json --videos all --download-videos --preprocess"
echo "prepare exit $?"
set -e

step "audio models (pinned) and VAD"
in_env ro "python scripts/download_audio_models.py --cache-dir $HF_HOME/hub --report $REP/audio-models.json"
export HF_HUB_OFFLINE=1
in_env ro "python scripts/cache_audio_features.py --cache-dir $CACHE" || echo "VAD exit $?"
# The check reads two fixed dev clips' media caches and their VAD, so it runs after VAD on $CACHE.
in_env ro "python scripts/check_audio_models.py --cache-dir $CACHE --model-report $REP/audio-models.json --report $REP/audio-models-check.json"

step "Whisper words, AST/CLAP, onsets"
in_env ro "CUDA_VISIBLE_DEVICES= python scripts/cache_speech_features.py --cache-dir $CACHE --model-report $REP/audio-models.json" || echo "speech exit $?"
in_env ro "CUDA_VISIBLE_DEVICES= python scripts/cache_event_features.py --cache-dir $CACHE --model-report $REP/audio-models.json" || echo "event exit $?"
in_env ro "python scripts/cache_onset_features.py --cache-dir $CACHE" || echo "onset exit $?"

step "CLIP visual features"
export HF_HUB_OFFLINE=0
in_env ro "CUDA_VISIBLE_DEVICES= python scripts/cache_visual_features.py --cache-dir $CACHE --batch-size 32" || echo "visual exit $?"

fi

step "sentence encoder for speech cues (pinned, same as scripts/prepare_speech_cues.py)"
export HF_HUB_OFFLINE=0
in_env ro "python - <<'PY'
import re
from huggingface_hub import snapshot_download
src = open('scripts/prepare_speech_cues.py').read()
model = re.search(r\"^MODEL='([^']+)'\", src, re.M).group(1)
revision = re.search(r\"^REVISION='([^']+)'\", src, re.M).group(1)
print(model, revision, snapshot_download(model, revision=revision))
PY"

step "speech cues and bridge, per subset"
for subset in dev test; do
  out="$REP/reframed-$subset-speech-cues-v1.json"
  [ -e "$out" ] || in_env ro "CUDA_VISIBLE_DEVICES= python scripts/prepare_speech_cues.py --cache-dir $CACHE --subset $subset --split-config configs/reframed_splits.json --min-silence 5 --silence-scale 30 --output $out" || echo "speech-cues $subset exit $?"
  in_env ro "python scripts/bridge_hpc_audio_caches.py --cache-root $CACHE --subset $subset --splits configs/reframed_splits.json --speech-cues $out --output-root $SR_ROOT/cache/reframed-$subset-bridge" || echo "bridge $subset exit $?"
done
step "done"
echo "PREP_DONE"
