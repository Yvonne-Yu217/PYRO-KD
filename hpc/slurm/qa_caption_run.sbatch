#!/bin/bash
# Caption QA (docs/CAPTION_QA_PROTOCOL.md, steps 1-5 and 7) on the rebuilt EgoSchema cache from
# qa_egoschema_prepare.sbatch, plus frame QA on the same pixels (the frame baseline the protocol binds to).
# All code runs from the clean main checkout $QAW. Every step skips an existing output or resumes it, so
# resubmitting after a requeue continues where it stopped.
#   sbatch --account=csci_ga_2271-2026fa --partition=c12m85-a100-1 --gres=gpu:1 \
#          --export=ALL,SPLIT=pilot hpc/slurm/qa_caption_run.sbatch
# OVER_BUDGET=drop|truncate (protocol step 6) must be given for heldout; the pilot defaults to drop.
#SBATCH --job-name=qa-caption
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --output=logs/qa-caption-%j.out
set -euo pipefail
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^CONDA_PREFIX_[0-9]+'); do unset "$v"; done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
SPLIT="${SPLIT:?set SPLIT=pilot or heldout}"
if [ "$SPLIT" = heldout ]; then OVER_BUDGET="${OVER_BUDGET:?freeze OVER_BUDGET=drop or truncate before held-out}"; else OVER_BUDGET="${OVER_BUDGET:-drop}"; fi
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache" HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
MODEL="$HF_HOME/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
ANSWERS=/scratch/yy5919/mtg-ad-transfer/Evaluation-datasets/egoschema/subset_answers.json
QAW="$SR_ROOT/PYRO-KD-qa"
IN="$SR_ROOT/qa/egoschema/inputs"
O="$SR_ROOT/qa/egoschema/$SPLIT"
mkdir -p "$O"
cd "$QAW"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "QA checkout is dirty"; exit 1; }
echo "[job] ${SLURM_JOB_ID:-local} on $(hostname) | QA commit $(git rev-parse HEAD) | split $SPLIT | over-budget $OVER_BUDGET"
source hpc/config.sh
step() { echo "=== $(date -Is) $*"; }
if command -v nvidia-smi >/dev/null 2>&1 && [ -e /dev/nvidia0 ]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  in_env ro "python -c 'import torch; assert torch.cuda.is_available(); print(\"cuda ok\")'"
fi

for C in U V_local; do
  [ -e "$O/$C-frames.jsonl" ] || ln -s "$IN/egoschema-$SPLIT-$C-rebuild.jsonl" "$O/$C-frames.jsonl"
done
sha256sum "$O"/*-frames.jsonl

step "frame QA on the rebuilt pixels (baseline)"
for C in U V_local; do
  in_env ro "python scripts/run_qa_vlm.py --model $MODEL --input $O/$C-frames.jsonl --output $O/frame-$C.jsonl --max-side 768 --max-new-tokens 16" || echo "frame QA $C exit $?"
done

step "1. caption moments"
for C in U V_local; do
  [ -e "$O/$C-moments.jsonl" ] || in_env ro "python scripts/build_caption_moments.py --frame-inputs $O/$C-frames.jsonl --word-budget no-audio --output $O/$C-moments.jsonl"
done

step "2. captions (P0, no audio, 768 px, 128 tokens)"
for C in U V_local; do
  in_env ro "python scripts/run_ad_vlm.py --model $MODEL --input $O/$C-moments.jsonl --output $O/$C-captions.jsonl --prior P0 --audio-context none --max-side 768 --max-new-tokens 128 --batch-size 1 --attn-impl sdpa"
done

step "3. QA inputs"
for C in U V_local; do
  [ -e "$O/$C-captions-qa.jsonl" ] || in_env ro "python scripts/build_caption_qa_inputs.py --evidence captions --frame-inputs $O/$C-frames.jsonl --moments $O/$C-moments.jsonl --captions $O/$C-captions.jsonl --expected-model $MODEL --expected-max-side 768 --expected-max-new-tokens 128 --frame-predictions $O/frame-$C.jsonl --over-budget $OVER_BUDGET --output $O/$C-captions-qa.jsonl"
done
[ -e "$O/question-only-qa.jsonl" ] || in_env ro "python scripts/build_caption_qa_inputs.py --evidence none --frame-inputs $O/U-frames.jsonl --output $O/question-only-qa.jsonl"

step "4. text-only processor check"
for N in U-captions question-only; do
  [ -e "$O/$N-processor.json" ] || in_env ro "python scripts/check_qa_processor.py --input $O/$N-qa.jsonl --model-path $MODEL --report $O/$N-processor.json --limit 10"
done

step "5. answers"
for N in U-captions V_local-captions question-only; do
  # run_qa_vlm.py exits 1 if any answer is not a single letter (e.g. cut off at 16 tokens, job 58210). Such rows
  # are settled, not retried, and the evaluator counts them incorrect, so log the exit and continue.
  in_env ro "python scripts/run_qa_vlm.py --model $MODEL --input $O/$N-qa.jsonl --output $O/$N-answers.jsonl --max-new-tokens 16" || echo "answers $N exit $?"
done

step "7. score (reads labels)"
for N in frame-U frame-V_local; do
  [ -e "$O/$N.evaluation.json" ] || in_env ro "python scripts/evaluate_egoschema_qa.py --input $O/$N.jsonl --answers $ANSWERS --split $SPLIT --output $O/$N.evaluation.json" || echo "score $N exit $?"
done
for N in U-captions V_local-captions question-only; do
  [ -e "$O/$N.evaluation.json" ] || in_env ro "python scripts/evaluate_egoschema_qa.py --input $O/$N-answers.jsonl --answers $ANSWERS --split $SPLIT --output $O/$N.evaluation.json" || echo "score $N exit $?"
done
step "done"
echo "QA_DONE"
