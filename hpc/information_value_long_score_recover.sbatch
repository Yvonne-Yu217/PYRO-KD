#!/bin/bash
#SBATCH --job-name=pyro-iv-long-score-recover
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
IV_ROOT=$IV_BASE/long-qa-v7
cd "$IV_BASE/analysis-long-v8"
test "$(git rev-parse HEAD)" = 3386d4a1d389480005605b63995c7e6a47435652
source hpc/config.sh
export CUDA_VISIBLE_DEVICES=''
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
# Use the existing isolated data environment; the model overlay is read-only.
in_env ro '/scratch/yy5919/pyro-data-env/bin/python -c "import pyarrow; print(pyarrow.__version__)"'
python3 - <<'PY'
import hashlib,json
from pathlib import Path
r=Path('/scratch/yy5919/pyro-information-value-20261203/long-qa-v7')
names=('U-matched','V-flat','V-hierarchical','AV-flat','AV-hierarchical','A_cue-shared','AV_v2-shared')
hashes={}
for name in names:
    p=r/'qa-predictions'/(name+'.jsonl')
    rows=[json.loads(s) for s in p.read_text().splitlines()]
    assert len(rows)==36 and len({x['id'] for x in rows})==36
    assert all(not x.get('error') for x in rows)
    hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
with (r/'score-recovery-prediction-hashes.json').open('x') as f:
    json.dump(hashes,f,indent=2)
print('All 252 existing predictions retained; no inference will run')
PY
for condition in U-matched V-flat V-hierarchical AV-flat AV-hierarchical A_cue-shared AV_v2-shared; do
  in_env ro "/scratch/yy5919/pyro-data-env/bin/python scripts/evaluate_video_mme_qa.py --input $IV_ROOT/qa-predictions/$condition.jsonl --annotations /scratch/yy5919/pyro-kd-derived/video-mme/annotations.parquet --output $IV_ROOT/qa-evaluation/$condition.json"
done
in_env ro "/scratch/yy5919/pyro-data-env/bin/python scripts/report_information_long_qa.py --root $IV_ROOT --output $IV_ROOT/qa-paired.json"
python3 - <<'PY'
import hashlib,json
from pathlib import Path
base=Path('/scratch/yy5919/pyro-information-value-20261203')
for name,expected in json.loads((base/'long-qa-v7/score-recovery-prediction-hashes.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected
p=base/'jobs/long-final-collection-v1/long-collect-after-57157.sbatch'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='2e3634c6095bc909cedb44b0fbc6ce76426cfab95db660c1bc0bfd83106986bb'
print('Inference outputs unchanged and original collection script verified')
PY
bash "$IV_BASE/jobs/long-final-collection-v1/long-collect-after-57157.sbatch"
