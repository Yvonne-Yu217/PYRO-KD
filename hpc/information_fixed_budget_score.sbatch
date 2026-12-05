#!/bin/bash
#SBATCH --job-name=pyro-iv-fixed-budget-score
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
IV_ROOT=$IV_BASE/fixed-budget-long-v3
cd "$IV_BASE/code-fixed-budget-v3"
test "$(git rev-parse HEAD)" = b7ebbe5862614b6fae9a3944770c23f15d6beb69
source hpc/config.sh
export CUDA_VISIBLE_DEVICES=''
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
set +e
python3 - <<'PY'
import json
from pathlib import Path
r=Path('/scratch/yy5919/pyro-information-value-20261203/fixed-budget-long-v3')
g=json.loads((r/'geometry.json').read_text());assert g['geometry_gate']
gate=json.loads((r.parent/'fixed-budget-ego-pilot-v3/pilot-gate.json').read_text())
if not gate['passed']:
    (r/'long-inference-skipped.json').write_text(json.dumps({'reason':'prespecified pilot gate failed','pilot_correct':gate['correct']})+'\n')
    print('Long inference skipped after failed development gate')
    raise SystemExit(20)
for name in g['qa_input_sha256']:
    actual=[json.loads(x) for x in (r/'qa-predictions'/(name+'.jsonl')).read_text().splitlines()]
    expected=[json.loads(x) for x in (r/'qa-inputs'/(name+'.jsonl')).read_text().splitlines()]
    assert len(actual)==len(expected)==36
    assert {x['id'] for x in actual}=={x['id'] for x in expected}
print('All seven conditions have exactly 36 predictions; failures remain in the denominator')
PY
IV_CHECK=$?
set -e
if test "$IV_CHECK" -eq 20; then exit 0; fi
if test "$IV_CHECK" -ne 0; then exit "$IV_CHECK"; fi
IV_CHANGED=$(python3 -c 'import json; print(" ".join(json.load(open("/scratch/yy5919/pyro-information-value-20261203/fixed-budget-long-v3/geometry.json"))["changed_conditions"]))')
for condition in $IV_CHANGED; do
  in_env ro "/scratch/yy5919/pyro-data-env/bin/python scripts/evaluate_video_mme_qa.py --input $IV_ROOT/qa-predictions/$condition.jsonl --annotations /scratch/yy5919/pyro-kd-derived/video-mme/annotations.parquet --output $IV_ROOT/qa-evaluation/$condition.json"
done
in_env ro "/scratch/yy5919/pyro-data-env/bin/python scripts/report_information_long_qa.py --root $IV_ROOT --output $IV_ROOT/qa-paired.json"
in_env ro "/scratch/yy5919/pyro-data-env/bin/python scripts/report_information_fixed_budget.py --before $IV_BASE/long-qa-v7 --after $IV_ROOT --output $IV_ROOT/budget-comparison.json"
python3 scripts/package_information_qa.py --root "$IV_ROOT" --output "$IV_ROOT/qa-package"
