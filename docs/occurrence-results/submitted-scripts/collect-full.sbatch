#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
#SBATCH --dependency=afterany:63530:63532
#SBATCH --kill-on-invalid-dep=yes
set -euo pipefail
BASE=/scratch/yy5919/pyro-occurrence-20261207
mkdir -p "$BASE/collection-full-v1"
sacct -X -n -P -j 63479,63480,63483,63494,63518,63524,63526,63529,63530,63532 \
  --format=JobID,JobIDRaw,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Restarts \
  > "$BASE/collection-full-v1/accounting.txt"
python3 "$BASE/collect_occurrence_results_v1.py" --base "$BASE" \
  --destination "$BASE/collection-full-v1" \
  --datasets reframed-dev ego-pilot reframed-test ego-heldout video-mme
