#!/bin/bash
# Cache the AV timing x VLM sweep clips (configs/reframed_sweep_splits.json), CPU only, with the same
# scripts, pinned models and silero-vad 6.2.3 overlay as sr_prepare_dev_vad623.sbatch.
# One job per subset so they run in parallel, each into its own cache:
#   SWEEP_SUBSET=dev  -> 84 tuning clips  -> $SR_ROOT/cache/reframed-sweep-tune  (+ bridge reframed-sweep-tune-bridge)
#   SWEEP_SUBSET=test -> 61 test-v2 clips -> $SR_ROOT/cache/reframed-sweep-testv2 (+ bridge reframed-sweep-testv2-bridge)
#   sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 --export=ALL,SWEEP_SUBSET=dev hpc/slurm/sr_prepare_sweep.sbatch
# Resubmitting resumes: finished media and feature caches are reused.
#SBATCH --job-name=sr-sweep-prep
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/sr-sweep-prep-%j.out
set -euo pipefail
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^CONDA_PREFIX_[0-9]+'); do unset "$v"; done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SUBSET="${SWEEP_SUBSET:?set SWEEP_SUBSET=dev or test}"
case "$SUBSET" in dev) NAME=tune ;; test) NAME=testv2 ;; *) echo "bad SWEEP_SUBSET $SUBSET"; exit 2 ;; esac
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache"
cd "$SR_ROOT/PYRO-KD"
echo "commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) subset=$SUBSET"
source hpc/config.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
SPLITS=configs/reframed_sweep_splits.json
DATA="$SR_ROOT/datasets/reframed"
CACHE="$SR_ROOT/cache/reframed-sweep-$NAME"
REP="$SR_ROOT/reports/sweep"
SILERO="$SR_ROOT/tmp/silero623"
SOURCE="${SWEEP_SOURCE_DIR:-/scratch/yy5919/mtg-ad-transfer/Evaluation-datasets/reframed/videos}"
mkdir -p "$CACHE" "$REP" logs
step() { echo "=== $(date -Is) $*"; }

step "silero-vad 6.2.3 overlay"
[ -d "$SILERO/silero_vad" ] || in_env rw "pip install -q --no-deps --target $SILERO silero-vad==6.2.3"
PY="PYTHONPATH=$SILERO python"
in_env ro "$PY -c \"import importlib.metadata as m; v=m.version('silero-vad'); print('silero-vad', v); assert v == '6.2.3'\""

step "media: copy from $SOURCE when present, else download; then 2 fps frames + WAV"
export HF_HUB_OFFLINE=0
in_env ro "$PY scripts/prepare_sweep_media.py --splits $SPLITS --subset $SUBSET --data-dir $DATA --cache-dir $CACHE --source-dir $SOURCE --report $REP/media-$NAME.json" || echo "media exit $? (failures listed in $REP/media-$NAME.json)"

export HF_HUB_OFFLINE=1
step "VAD (6.2.3)"
in_env ro "$PY scripts/cache_audio_features.py --cache-dir $CACHE" || echo "VAD exit $?"
step "Whisper words"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/cache_speech_features.py --cache-dir $CACHE --model-report $SR_ROOT/reports/audio-models.json" || echo "speech exit $?"
step "AST/CLAP events"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/cache_event_features.py --cache-dir $CACHE --model-report $SR_ROOT/reports/audio-models.json" || echo "event exit $?"
step "onsets"
in_env ro "$PY scripts/cache_onset_features.py --cache-dir $CACHE" || echo "onset exit $?"
step "CLIP visual features"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/cache_visual_features.py --cache-dir $CACHE --batch-size 32" || echo "visual exit $?"

step "speech cues and bridge"
out="$REP/reframed-sweep-$NAME-speech-cues.json"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/prepare_speech_cues.py --cache-dir $CACHE --subset $SUBSET --split-config $SPLITS --min-silence 5 --silence-scale 30 --output $out" || echo "speech-cues exit $?"
in_env ro "$PY scripts/bridge_hpc_audio_caches.py --cache-root $CACHE --subset $SUBSET --splits $SPLITS --speech-cues $out --output-root $SR_ROOT/cache/reframed-sweep-$NAME-bridge" || echo "bridge exit $?"

step "coverage summary"
in_env ro "python - <<'PY'
import json, pathlib
from src.datasets.frozen_membership import frozen_video_ids
ids = frozen_video_ids(json.load(open('$SPLITS')), '$SUBSET')
bridge = pathlib.Path('$SR_ROOT/cache/reframed-sweep-$NAME-bridge')
files = ['manifest.json', 'audio_features.json', 'speech_features.json', 'event_features.json', 'onset_features.json', 'visual_features.json']
for f in files:
    print(f, sum((pathlib.Path('$CACHE') / i / f).exists() for i in ids), '/', len(ids))
print('audio_cues.json (bridge)', sum((bridge / i / 'audio_cues.json').exists() for i in ids), '/', len(ids))
PY" || true
step "done"
echo "PREP_DONE"
