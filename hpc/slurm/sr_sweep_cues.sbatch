#!/bin/bash
# After all shards of one sweep set are cached (sr_prepare_sweep.sbatch): link the shard clip directories into
# one cache root, then run speech cues (min-silence 5, silence-scale 30, as before) and the bridge that writes
# audio_cues.json per clip. Output bridge: $SR_ROOT/cache/sweep/<NAME>-bridge (use it as PYRO_CACHE).
#   sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 --dependency=afterany:<shard jobs> \
#     --export=ALL,SWEEP_SPLITS=...,SWEEP_SUBSET=dev,SWEEP_NAME=rf-val-tune hpc/slurm/sr_sweep_cues.sbatch
#SBATCH --job-name=sr-sweep-cues
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/sr-sweep-cues-%j.out
set -euo pipefail
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^CONDA_PREFIX_[0-9]+'); do unset "$v"; done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SPLITS="${SWEEP_SPLITS:?}"; SUBSET="${SWEEP_SUBSET:?}"; NAME="${SWEEP_NAME:?}"
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache" HF_HUB_OFFLINE=1
cd "$SR_ROOT/PYRO-KD"
echo "commit $(git rev-parse HEAD) splits=$SPLITS subset=$SUBSET name=$NAME"
source hpc/config.sh
SILERO="$SR_ROOT/tmp/silero623"
PY="PYTHONPATH=$SILERO python"
MERGED="$SR_ROOT/cache/sweep/$NAME-merged"
BRIDGE="$SR_ROOT/cache/sweep/$NAME-bridge"
REP="$SR_ROOT/reports/sweep"
mkdir -p "$MERGED" "$REP"
for shard in "$SR_ROOT"/cache/sweep/"$NAME"-s*; do
  for clip in "$shard"/*/; do
    if [ -f "$clip/manifest.json" ]; then ln -sfn "${clip%/}" "$MERGED/$(basename "$clip")"; fi
  done
done
echo "merged clips: $(ls "$MERGED" | wc -l)"
# Cues and bridge need every listed clip; restrict this subset to clips whose caches are complete and record
# the rest as missing (membership itself is unchanged; missing clips are reported, never replaced).
AVAIL="$REP/$NAME-available-splits.json"
in_env ro "python scripts/sweep_available_splits.py --splits $SPLITS --subset $SUBSET --cache-dir $MERGED --output $AVAIL"
out="$REP/$NAME-speech-cues.json"
in_env ro "CUDA_VISIBLE_DEVICES= $PY scripts/prepare_speech_cues.py --cache-dir $MERGED --subset $SUBSET --split-config $AVAIL --min-silence 5 --silence-scale 30 --output $out"
in_env ro "$PY scripts/bridge_hpc_audio_caches.py --cache-root $MERGED --subset $SUBSET --splits $AVAIL --speech-cues $out --output-root $BRIDGE"
echo "audio_cues.json: $(ls "$BRIDGE"/*/audio_cues.json 2>/dev/null | wc -l)"
echo "CUES_DONE"
