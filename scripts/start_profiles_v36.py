"""Start the V36 supervisor in an isolated Python process."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    environment = dict(os.environ)
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        environment.pop(name, None)
    environment['PYTHONDONTWRITEBYTECODE'] = '1'
    command = [sys.executable, '-I', '-S', '-B',
               str(ROOT/'scripts/run_profiles_v36.py'), *(sys.argv[1:] if argv is None else argv)]
    return subprocess.call(command, cwd=ROOT, env=environment)


if __name__ == '__main__':
    raise SystemExit(main())
