"""V36: unified numerical worker, editor and feedback trainer on one service."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PATHS = ('artifacts/cv-skeleton-runtime-v1/deps',
         'artifacts/service-runtime-v1/deps', 'runtime/algorithm-deps', 'src', 'scripts')


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not sys.flags.isolated or not sys.flags.no_site:
        environment = dict(os.environ)
        for name in ('PYTHONPATH', 'PYTHONHOME'):
            environment.pop(name, None)
        environment['PYTHONDONTWRITEBYTECODE'] = '1'
        # Windows CRT execv does not preserve arguments containing spaces.
        # Keep the parent alive and use subprocess's Windows list quoting.
        return subprocess.call([sys.executable, '-I', '-S', '-B',
                                str(ROOT/'scripts/run_profiles_v36.py'), *arguments],
                               cwd=ROOT, env=environment)
    sys.dont_write_bytecode = True
    # This first import is also local when the script is launched with -I -S.
    sys.path[:0] = [str(ROOT/name) for name in PATHS]
    from cad_recovery.unified_service_entry_v1 import main as launch
    return launch(arguments, root=ROOT)


if __name__ == '__main__':
    raise SystemExit(main())
