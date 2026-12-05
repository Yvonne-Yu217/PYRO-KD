#!/bin/bash
# Rebuild the EgoSchema media cache (10 pilot + 490 held-out clips) and CLIP visual features from Yvonne's
# raw videos into the submitter's scratch, then build the U and V_local frame-QA inputs for both splits.
# The team's own cache (/scratch/yy5919/pyro-kd-derived/cache/egoschema) is private, so caption QA
# (docs/CAPTION_QA_PROTOCOL.md) runs on this rebuild: frame QA is rerun on the same pixels, and the
# team's published frame-QA results are compared only descriptively.
# Settings match scripts/preprocess_egoschema_pilot.py (2 fps, 768 px) and scripts/build_egoschema_qa_inputs.py.
# Code runs from a detached checkout of origin/main ($QAW), so caption/QA fingerprints stay fixed.
#   sbatch --account=csci_ga_2271-2026fa --partition=n2c48m24 hpc/slurm/qa_egoschema_prepare.sbatch
#SBATCH --job-name=qa-ego-prep
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --output=logs/qa-ego-prep-%j.out
set -euo pipefail
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^CONDA_PREFIX_[0-9]+'); do unset "$v"; done
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/slurm/bin PYTHONNOUSERSITE=1
SR_ROOT="${SR_ROOT:-/scratch/$USER/pyro-sr}"
export ENV_DIR="$SR_ROOT/env" HF_HOME="$SR_ROOT/hf_cache" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
QAW="$SR_ROOT/PYRO-KD-qa"
QA_COMMIT="${QA_COMMIT:-714cbaa}"
RAW=/scratch/yy5919/mtg-ad-transfer/Evaluation-datasets/egoschema
CACHE="$SR_ROOT/cache/egoschema"
OUT="$SR_ROOT/qa/egoschema"
mkdir -p "$CACHE" "$OUT/inputs" "$OUT/reports"
step() { echo "=== $(date -Is) $*"; }

step "QA checkout at $QA_COMMIT"
if [ ! -d "$QAW" ]; then
  git -C "$SR_ROOT/PYRO-KD" fetch -q origin
  git -C "$SR_ROOT/PYRO-KD" worktree add --detach "$QAW" "$QA_COMMIT"
fi
cd "$QAW"
[ "$(git rev-parse --short=7 HEAD)" = "$QA_COMMIT" ] || { echo "QA checkout is not at $QA_COMMIT"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "QA checkout is dirty"; exit 1; }
source hpc/config.sh

step "source hashes vs the frozen protocol (configs/egoschema_qa_frozen.json)"
in_env ro "python - <<'PY'
import hashlib, json
frozen = json.load(open('configs/egoschema_qa_frozen.json'))
q = hashlib.sha256(open('$RAW/questions.json', 'rb').read()).hexdigest()
a = hashlib.sha256(open('$RAW/subset_answers.json', 'rb').read()).hexdigest()
print('questions', q, 'frozen', frozen['questions_sha256'], q == frozen['questions_sha256'])
print('answers  ', a, 'frozen', frozen['answers_sha256_from_membership_only'], a == frozen['answers_sha256_from_membership_only'])
assert q == frozen['questions_sha256'], 'questions.json differs from the frozen protocol'
PY"

step "media: 2 fps, 768 px, silent check (pilot + held-out, 12 workers)"
in_env ro "python - <<'PY'
import json, multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, '.')
from src.datasets.frozen_membership import egoschema_ids
from src.utils.media import preprocess_video, cache_is_complete, cache_is_current
from scripts.preprocess_video_mme import sha
cfg = json.load(open('configs/egoschema_pilot.json'))
ids = egoschema_ids(cfg, 'pilot') + egoschema_ids(cfg, 'heldout')
raw, cache = Path('$RAW/videos'), Path('$CACHE')
def one(ident):
    try:
        src = raw / (ident + '.mp4')
        m = preprocess_video(src, cache / ident, fps=2., max_side=768)
        if not cache_is_current(m) or not cache_is_complete(m): raise ValueError('stale/incomplete cache')
        if m['audio_path'] is not None or m['media_info']['has_audio']: raise ValueError('unexpected audio')
        if abs(len(m['frames']) / 2 - m['media_info']['duration']) > 1: raise ValueError('frame coverage mismatch')
        return {'video_id': ident, 'complete': True, 'frames': len(m['frames']), 'duration': m['media_info']['duration'],
                'source_sha256': sha(src), 'manifest_sha256': sha(cache / ident / 'manifest.json')}
    except Exception as exc:
        return {'video_id': ident, 'complete': False, 'error': repr(exc)}
# Python 3.14 defaults to forkserver, which cannot re-import a script read from stdin (job 58184).
with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context('fork')) as pool:
    results = list(pool.map(one, ids))
bad = [r for r in results if not r['complete']]
json.dump({'complete': not bad, 'n': len(results), 'failed': bad, 'results': results},
          open('$OUT/reports/media.json', 'w'), indent=1)
print('media complete', len(results) - len(bad), 'of', len(results), 'failed', [b['video_id'] for b in bad][:10])
PY"

step "CLIP visual features (CPU)"
in_env ro "CUDA_VISIBLE_DEVICES= python scripts/cache_visual_features.py --cache-dir $CACHE --batch-size 32" || echo "visual exit $?"

step "frame-QA inputs (U, V_local; pilot and held-out)"
for split in pilot heldout; do
  for sel in U V_local; do
    o="$OUT/inputs/egoschema-$split-$sel-rebuild.jsonl"
    [ -e "$o" ] || in_env ro "python scripts/build_egoschema_qa_inputs.py --questions $RAW/questions.json --cache-dir $CACHE --output $o --split $split --selector $sel" || echo "inputs $split $sel exit $?"
  done
done
sha256sum "$OUT"/inputs/*.jsonl | tee "$OUT/reports/inputs.sha256"
step "done"
echo "PREP_DONE"
