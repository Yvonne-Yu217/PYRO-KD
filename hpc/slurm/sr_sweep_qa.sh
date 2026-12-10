#!/bin/bash
# Stage C of the AV timing x VLM sweep: Video-MME multiple-choice QA (descriptive), long and medium subsets.
# Run through hpc/slurm/sr_stage.sbatch:
#   sr_stage.sbatch bash hpc/slurm/sr_sweep_qa.sh build              # CPU: annotations + inputs
#   sr_stage.sbatch bash hpc/slurm/sr_sweep_qa.sh run <label> <path>  # GPU: answers for every input
#   sr_stage.sbatch bash hpc/slurm/sr_sweep_qa.sh score <label>       # CPU: accuracy per condition
# Protocol as configs/long_audio_qa_frozen.json: max_side 224, max_new_tokens 16, 4 frames / moment over 2 s,
# K = 5/min, flat allocation, audio timeline. Selectors use the frozen sweep specs (sweep-frozen-v1)
# from configs/experiments/sweep_test_rf_v2.toml. Caches: $SR_ROOT/cache/sweep/vmme-{long,medium}-{merged,bridge}.
set -euo pipefail
R=${SR_ROOT:-/scratch/rj3089/pyro-sr}
OUT=$R/outputs/sweep-qa
ANN=$R/datasets/video-mme/test.parquet
SHA=7fffab8ed38ecc2f9f0eca4c44d8a11636f0ee96116ede83580c8b9ae0faf986
SEL=configs/experiments/sweep_test_rf_v2.toml
# pyarrow (annotation parquet) is not in the shared env: a private overlay, as for silero-vad 6.2.3
PA=$R/tmp/pyarrow
python -c 'import pyarrow' 2>/dev/null || {
  [ -d "$PA/pyarrow" ] || python -m pip install -q --no-deps --target "$PA" pyarrow
  export PYTHONPATH="$PA${PYTHONPATH:+:$PYTHONPATH}"
  python -c 'import pyarrow; print("pyarrow", pyarrow.__version__)'
}
# condition: builder selector | config key ("-" = none)
CONDITIONS="U:U:- V_local:V_local:- A_cue_T00:A_cue:A_cue_T00 A_cue_T11:A_cue:A_cue_T11 AV_v2_T00:AV:AV_v2_T00 AV_v2_T11:AV:AV_v2_T11"

subsets() { echo "long medium"; }

build() {
  mkdir -p "$(dirname "$ANN")"
  if [ ! -f "$ANN" ]; then
    curl -sfL -o "$ANN.part" "https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/ead1408f75b618502df9a1d8e0950166bf0a2a0b/videomme/test-00000-of-00001.parquet"
    mv "$ANN.part" "$ANN"
  fi
  echo "$SHA  $ANN" | sha256sum -c -
  for s in $(subsets); do
    mkdir -p "$OUT/$s/inputs"
    for c in $CONDITIONS; do
      IFS=: read -r name sel key <<<"$c"
      f="$OUT/$s/inputs/$name.jsonl"
      [ -f "$f" ] && { echo "keep $f"; continue; }
      extra=()
      [ "$key" != "-" ] && extra=(--selection-config "$SEL" --config-selector "$key")
      python scripts/build_long_qa_inputs.py --annotations "$ANN" \
        --membership "configs/video_mme_${s}_questions.json" --subset "configs/video_mme_${s}_subset.json" \
        --budget configs/reframed_splits.json --cache-dir "$R/cache/sweep/vmme-$s-merged" \
        --cue-cache-dir "$R/cache/sweep/vmme-$s-bridge" --selector "$sel" --audio-context timeline \
        --split-label "$s-heldout" "${extra[@]}" --output "$f"
    done
  done
}

run() {
  label=$1; model=$2
  # Long questions carry up to ~1000 frames: reduce allocator fragmentation, and keep going past a file
  # with errors (the runner resumes and retries errored questions on the next run). Exit 1 if any remain.
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  failed=0
  for s in $(subsets); do
    mkdir -p "$OUT/$s/preds-$label"
    for f in "$OUT/$s"/inputs/*.jsonl; do
      python scripts/run_qa_vlm.py --input "$f" --output "$OUT/$s/preds-$label/$(basename "$f")" \
        --model "$model" --max-side 224 --max-new-tokens 16 || { failed=1; echo "[qa] errors in $s/$(basename "$f")"; }
    done
  done
  return $failed
}

score() {
  label=$1
  for s in $(subsets); do
    mkdir -p "$OUT/$s/scores-$label"
    for f in "$OUT/$s/preds-$label"/*.jsonl; do
      case "$f" in *.attempts.jsonl) continue ;; esac   # runner side files, not predictions
      [ -e "$OUT/$s/scores-$label/$(basename "${f%.jsonl}").json" ] && continue   # already scored
      python scripts/evaluate_video_mme_qa.py --input "$f" --annotations "$ANN" --split "$s-heldout" \
        --membership "configs/video_mme_${s}_questions.json" --subset "configs/video_mme_${s}_subset.json" \
        --output "$OUT/$s/scores-$label/$(basename "${f%.jsonl}").json" \
        || echo "[score] $s/$(basename "$f") incomplete (errors count as wrong); continuing"
    done
  done
}

"$@"
