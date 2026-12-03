#!/bin/bash
#SBATCH --job-name=pyro-iv-dev-eval
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/analysis-v1
test "$(git rev-parse --short=7 HEAD)" = 0f74a2e
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''
source hpc/config.sh
in_env ro 'python scripts/report_information_value.py --root /scratch/yy5919/pyro-information-value-20261203/dev-v3 --output /scratch/yy5919/pyro-information-value-20261203/dev-v3-analysis'
for prior in P0 P1; do
  in_env ro "/scratch/yy5919/pyro-tts-env/bin/python scripts/render_ad_piper.py --input /scratch/yy5919/pyro-information-value-20261203/dev-v3/generations-$prior.jsonl --voice-dir /scratch/yy5919/pyro-kd-derived/models/piper-ljspeech-medium --output-dir /scratch/yy5919/pyro-information-value-20261203/dev-v3-tts-$prior"
  in_env ro "python scripts/finalize_information_value_tts.py --root /scratch/yy5919/pyro-information-value-20261203/dev-v3 --rendered /scratch/yy5919/pyro-information-value-20261203/dev-v3-tts-$prior/rendered.jsonl --prior $prior --output /scratch/yy5919/pyro-information-value-20261203/dev-v3-final-$prior"
  in_env ro "python scripts/evaluate_information_captions.py --config configs/experiments/reframed_dev_av_v2.toml --root /scratch/yy5919/pyro-information-value-20261203/dev-v3 --input /scratch/yy5919/pyro-information-value-20261203/dev-v3-final-$prior/final.jsonl --output /scratch/yy5919/pyro-information-value-20261203/dev-v3-analysis/captions-$prior.json"
done
