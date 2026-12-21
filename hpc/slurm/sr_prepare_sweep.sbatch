#!/bin/bash
# Sweep caching, one shard: media (2 fps frames + WAV) -> VAD (silero-vad 6.2.3 overlay) -> Whisper words ->
# AST/CLAP events -> onsets -> CLIP features, into $SR_ROOT/cache/sweep/<NAME>-s<i>. CPU only.
# Speech cues and the bridge run afterwards over all shards (hpc/slurm/sr_sweep_cues.sbatch).
# Environment:
#   SWEEP_SPLITS  configs/reframed_sweep_splits.json | configs/reframed_sweep_train_splits.json | configs/mtg_ad_sweep_splits.json
#   SWEEP_SUBSET  dev | test
#   SWEEP_NAME    short name, e.g. rf-val-tune
#   SWEEP_SHARD   i/n (default 0/1)
#   SWEEP_DATA    dataset dir with metadata + videos/ (default: REFRAMED under $SR_ROOT/datasets/reframed)
#   SWEEP_SOURCE  read-only directory to copy <id>.mp4 from
#   SWEEP_WHISPER / SWEEP_LANGUAGE / SWEEP_MODEL_REPORT  ASR model, language and pinned report (default English
#                 small.en with reports/audio-models.json; Video-MME uses Systran/faster-whisper-small, auto,
#                 reports/multilingual-speech-download.json, as the team's long-video caches)
#   sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 --export=ALL,SWEEP_SPLITS=...,SWEEP_SUBSET=dev,SWEEP_NAME=rf-val-tune hpc/slurm/sr_prepare_sweep.sbatch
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
SPLITS="${SWEEP_SPLITS:?}"; SUBSET="${SWEEP_SUBSET:?}"; NAME="${SWEEP_NAME:?}"; SHARD="${SWEEP_SHARD:-0/1}"
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache"
cd "$SR_ROOT/PYRO-KD"
echo "commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) splits=$SPLITS subset=$SUBSET name=$NAME shard=$SHARD"
source hpc/config.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
DATA="${SWEEP_DATA:-$SR_ROOT/datasets/reframed}"
CACHE="$SR_ROOT/cache/sweep/$NAME-s${SHARD%%/*}"
REP="$SR_ROOT/reports/sweep"
SILERO="$SR_ROOT/tmp/silero623"
SRC_ARG=""; [ -n "${SWEEP_SOURCE:-}" ] && SRC_ARG="--source-dir $SWEEP_SOURCE"
mkdir -p "$CACHE" "$REP" logs
step() { echo "=== $(date -Is) $*"; }

step "silero-vad 6.2.3 overlay"
[ -d "$SILERO/silero_vad" ] || in_env rw "pip install -q --no-deps --target $SILERO silero-vad==6.2.3"
PY="PYTHONPATH=$SILERO python"
in_env ro "$PY -c \"import importlib.metadata as m; v=m.version('silero-vad'); print('silero-vad', v); assert v == '6.2.3'\""

step "media"
export HF_HUB_OFFLINE=0
in_env ro "$PY scripts/prepare_sweep_media.py --splits $SPLITS --subset $SUBSET --shard $SHARD --data-dir $DATA --cache-dir $CACHE $SRC_ARG --report $REP/media-$NAME-s${SHARD%%/*}.json" || echo "media exit $? (see report)"

export HF_HUB_OFFLINE=1
step "VAD (6.2.3)"
in_env ro "$PY scripts/cache_audio_features.py --cache-dir $CACHE" || echo "VAD exit $?"
step "Whisper words"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/cache_speech_features.py --cache-dir $CACHE --model-report ${SWEEP_MODEL_REPORT:-$SR_ROOT/reports/audio-models.json} --model-id ${SWEEP_WHISPER:-Systran/faster-whisper-small.en} --language ${SWEEP_LANGUAGE:-en}" || echo "speech exit $?"
step "AST/CLAP events"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/cache_event_features.py --cache-dir $CACHE --model-report $SR_ROOT/reports/audio-models.json" || echo "event exit $?"
step "onsets"
in_env ro "$PY scripts/cache_onset_features.py --cache-dir $CACHE" || echo "onset exit $?"
step "CLIP visual features"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/cache_visual_features.py --cache-dir $CACHE --batch-size 32" || echo "visual exit $?"

step "coverage"
for f in manifest.json audio_features.json speech_features.json event_features.json onset_features.json visual_features.json; do
  echo "$f $(ls "$CACHE"/*/"$f" 2>/dev/null | wc -l)"
done
step "done"
echo "PREP_DONE"
