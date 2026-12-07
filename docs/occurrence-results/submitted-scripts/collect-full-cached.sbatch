#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
#SBATCH --dependency=afterany:63530:63661
#SBATCH --kill-on-invalid-dep=yes
set -euo pipefail
BASE=/scratch/yy5919/pyro-occurrence-20261207
test "$(sha256sum "$BASE/collect_occurrence_results_v2.py" | cut -d' ' -f1)" = 0f0892824d2a1e039b4d93fa0388572a7ba26533ece489f816a4e2ceae66c4c5
mkdir -p "$BASE/collection-full-v2"
sacct -X -n -P -j 63479,63480,63483,63494,63518,63524,63526,63529,63530,63532,63566,63612,63660,63661 \
  --format=JobID,JobIDRaw,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Restarts \
  > "$BASE/collection-full-v2/accounting.txt"
python3 "$BASE/collect_occurrence_results_v2.py" --base "$BASE" \
  --destination "$BASE/collection-full-v2" \
  --datasets reframed-dev ego-pilot reframed-test ego-heldout video-mme
