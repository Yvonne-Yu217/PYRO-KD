"""Every committed shell and Slurm script must at least parse."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(p for d in ('hpc', 'scripts') for ext in ('*.sh', '*.sbatch', '*.slurm') for p in (ROOT / d).rglob(ext))


def test_scripts_are_found():
    assert ROOT / 'hpc' / 'setup_env.sh' in SCRIPTS


@pytest.mark.parametrize('script', SCRIPTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_script_parses(script):
    result = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
