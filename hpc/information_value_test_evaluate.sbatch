#!/bin/bash
#SBATCH --job-name=pyro-iv-test-eval
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/code-v5
test "$(git rev-parse --short=7 HEAD)" = 5c46542
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''
source hpc/config.sh
in_env ro 'python scripts/report_information_value.py --root /scratch/yy5919/pyro-information-value-20261203/test-v5 --output /scratch/yy5919/pyro-information-value-20261203/test-v5-analysis'
for prior in P0 P1; do
  in_env ro "/scratch/yy5919/pyro-tts-env/bin/python scripts/render_ad_piper.py --input /scratch/yy5919/pyro-information-value-20261203/test-v5/generations-$prior.jsonl --voice-dir /scratch/yy5919/pyro-kd-derived/models/piper-ljspeech-medium --output-dir /scratch/yy5919/pyro-information-value-20261203/test-v5-tts-$prior"
  in_env ro "python scripts/finalize_information_value_tts.py --root /scratch/yy5919/pyro-information-value-20261203/test-v5 --rendered /scratch/yy5919/pyro-information-value-20261203/test-v5-tts-$prior/rendered.jsonl --prior $prior --output /scratch/yy5919/pyro-information-value-20261203/test-v5-final-$prior"
  in_env ro "python scripts/evaluate_information_captions.py --config configs/experiments/information_value_reframed_test.toml --root /scratch/yy5919/pyro-information-value-20261203/test-v5 --input /scratch/yy5919/pyro-information-value-20261203/test-v5-final-$prior/final.jsonl --output /scratch/yy5919/pyro-information-value-20261203/test-v5-analysis/captions-$prior.json"
done

in_env ro 'python scripts/diagnose_information_value.py --root /scratch/yy5919/pyro-information-value-20261203/test-v5 --output /scratch/yy5919/pyro-information-value-20261203/test-v5-analysis/diagnostics.json'
