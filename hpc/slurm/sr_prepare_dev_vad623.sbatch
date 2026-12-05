#!/bin/bash
# Rebuild only the 10 REFRAMED dev clips with silero-vad 6.2.3 (the uv.lock pin), into a separate cache, so the
# AV_v2 reproduction runs on the same VAD as the team's caches. Everything else is as in
# sr_prepare_reframed.sbatch. Existing caches (reframed, reframed-dev-bridge, reframed-test-bridge) are untouched.
#
# Why: hpc/setup_env.sh upgrades silero-vad unpinned (6.3 here). On Yvonne's own WAVs, 6.2.3 reproduces her
# VAD exactly and 6.3 does not (docs/results/soundtrack-residual/RUN_LOG.md, "Cache comparison").
#   sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 hpc/slurm/sr_prepare_dev_vad623.sbatch
#SBATCH --job-name=sr-prep-vad623
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sr-prep-vad623-%j.out
set -euo pipefail
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^CONDA_PREFIX_[0-9]+'); do unset "$v"; done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache"
cd "$SR_ROOT/PYRO-KD"
echo "commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
source hpc/config.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
DATA="$SR_ROOT/datasets/reframed"
CACHE="$SR_ROOT/cache/reframed-vad623"
REP="$SR_ROOT/reports/vad623"
SILERO="$SR_ROOT/tmp/silero623"
mkdir -p "$CACHE" "$REP"
step() { echo "=== $(date -Is) $*"; }

step "silero-vad 6.2.3 overlay (no deps; torch etc. from the env)"
[ -d "$SILERO/silero_vad" ] || in_env rw "pip install -q --no-deps --target $SILERO silero-vad==6.2.3"
# Every Python step below runs with the overlay first on sys.path; fail if it does not take effect.
PY="PYTHONPATH=$SILERO python"
in_env ro "$PY -c \"import importlib.metadata as m, silero_vad; v=m.version('silero-vad'); print('silero-vad', v, silero_vad.__file__, 'faster-whisper', m.version('faster-whisper')); assert v == '6.2.3'\""

step "dev membership check and media (videos already downloaded; no download)"
in_env ro "$PY scripts/prepare_reframed.py --data-dir $DATA --cache-dir $CACHE --splits-out $REP/reframed_splits.regenerated.json --videos pilot --preprocess"
in_env ro "$PY - <<'PY'
import json
frozen = json.load(open('configs/reframed_splits.json'))
regen = json.load(open('$REP/reframed_splits.regenerated.json'))
assert [c['video_id'] for c in frozen['clips']] == [c['video_id'] for c in regen['clips']], 'dev membership differs'
print('dev membership identical:', len(frozen['clips']))
PY"

step "VAD (6.2.3), Whisper words, AST/CLAP, onsets, CLIP"
in_env ro "$PY scripts/cache_audio_features.py --cache-dir $CACHE"
in_env ro "$PY scripts/check_audio_models.py --cache-dir $CACHE --model-report $SR_ROOT/reports/audio-models.json --report $REP/audio-models-check.json"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/cache_speech_features.py --cache-dir $CACHE --model-report $SR_ROOT/reports/audio-models.json"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/cache_event_features.py --cache-dir $CACHE --model-report $SR_ROOT/reports/audio-models.json"
in_env ro "$PY scripts/cache_onset_features.py --cache-dir $CACHE"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/cache_visual_features.py --cache-dir $CACHE --batch-size 32"

step "speech cues and dev bridge"
out="$REP/reframed-dev-speech-cues-vad623.json"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/prepare_speech_cues.py --cache-dir $CACHE --subset dev --split-config configs/reframed_splits.json --min-silence 5 --silence-scale 30 --output $out"
in_env ro "$PY scripts/bridge_hpc_audio_caches.py --cache-root $CACHE --subset dev --splits configs/reframed_splits.json --speech-cues $out --output-root $SR_ROOT/cache/reframed-dev-bridge-vad623"
step "done"
echo "PREP_DONE"
