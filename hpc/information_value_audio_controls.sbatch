#!/bin/bash
#SBATCH --job-name=pyro-iv-audio-controls
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
cd /scratch/yy5919/pyro-information-value-20261203/analysis-audio-probe-v1
test "$(git rev-parse HEAD)" = 2a4cccb7fb0eaafe896d213394fe9ae78117a71d
export PYTHONUNBUFFERED=1
source hpc/config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
in_env ro 'python scripts/probe_information_audio_judge.py --config-source /scratch/yy5919/pyro-information-value-20261203/dev-v5/prepared.json --output /scratch/yy5919/pyro-information-value-20261203/audio-judge-controls-v1'
