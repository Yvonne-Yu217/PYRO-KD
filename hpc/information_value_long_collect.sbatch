#!/bin/bash
#SBATCH --job-name=pyro-iv-long-collect
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=batch-%j.out
#SBATCH --error=batch-%j.err
set -euo pipefail
IV_BASE=/scratch/yy5919/pyro-information-value-20261203
IV_ROOT=$IV_BASE/long-qa-v7
IV_OUT=$IV_BASE/long-final-collection-v1
test -f "$IV_ROOT/qa-paired.json"
test ! -e "$IV_OUT"
mkdir "$IV_OUT"
test "$(git -C "$IV_BASE/analysis-report-v2" rev-parse HEAD)" = 6df98f7da3c2521d84fe728bf4c9b7d1ce78e34a
test "$(git -C "$IV_BASE/analysis-resume-v1" rev-parse HEAD)" = 1a1fd69af037843a0d61a34b9f351830b6c6515e
python3 - <<'PY'
import hashlib
from pathlib import Path
p=Path('/scratch/yy5919/pyro-information-value-20261203/analysis-export-audit-v1')
expected={'audit_information_qa_export.py':'09337f2968ce8ac3b93a9772dd449d4ef7644efb5e010b851630fc87c5476435',
          'package_information_qa.py':'14f7f7a8cb2bcf7ed04adfe15cc67f4d30f76d15741976eb0fccff94595dd709'}
for name,digest in expected.items():
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
PY
python3 "$IV_BASE/analysis-export-audit-v1/audit_information_qa_export.py" --root "$IV_ROOT" --output "$IV_OUT/video-mme-export-audit.json"
python3 "$IV_BASE/analysis-report-v2/scripts/diagnose_information_value.py" --root "$IV_ROOT" --output "$IV_OUT/video-mme-diagnostics.json"
python3 "$IV_BASE/analysis-resume-v1/scripts/compact_information_diagnostics.py" --input "$IV_OUT/video-mme-diagnostics.json" --output "$IV_OUT/video-mme-diagnostics-summary.json"
python3 "$IV_BASE/analysis-export-audit-v1/package_information_qa.py" --root "$IV_ROOT" --output "$IV_OUT/qa-package"
python3 - <<'PY'
import hashlib,json,zipfile
from pathlib import Path
p=Path('/scratch/yy5919/pyro-information-value-20261203/long-final-collection-v1')
f=p/'video-mme-diagnostics.json';z=p/'video-mme-diagnostics.zip'
with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED) as archive:
    archive.write(f,f.name)
assert z.stat().st_size<=1048576
manifest={q.name:{'bytes':q.stat().st_size,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()} for q in (f,z)}
(p/'diagnostics-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest))
PY
