"""Install or launch the selected standalone Web package from a Git checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT_PACKAGE = ROOT / '.unified-service' / 'v36-api-frontend-guard'
RECIPE = 'configs/unified-runtime-sources-v4.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', action='store_true')
    parser.add_argument('--runtime-archive', type=Path)
    parser.add_argument('--retained-runtime-archive',type=Path)
    parser.add_argument('--package', type=Path, default=DEFAULT_PACKAGE)
    args, launch_args = parser.parse_known_args(argv)
    package = args.package.resolve()
    for path in (args.package.absolute(), *args.package.absolute().parents):
        if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
            parser.error('Linked installation directories are not supported.')
    if package == ROOT or ROOT.is_relative_to(package):
        parser.error('The standalone package must not replace the checkout.')
    environment = dict(os.environ)
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        environment.pop(name, None)
    environment['PYTHONDONTWRITEBYTECODE'] = '1'

    def run(command, cwd):
        return subprocess.call(command, cwd=cwd, env=environment)

    if args.install:
        archive = args.runtime_archive or ROOT / 'release-assets' / 'runtime-win-cp314-v31-20261125.zip'
        if not archive.is_file():
            parser.error('Provide the runtime ZIP with --runtime-archive; see QUICKSTART.md.')
        if not package.exists():
            retained=args.retained_runtime_archive or ROOT/'release-assets/retained-c12-runtime-v1.zip'
            if not retained.is_file():
                parser.error('Provide retained-c12-runtime-v1.zip with --retained-runtime-archive; see QUICKSTART.md.')
            code = run([sys.executable, '-I', '-S', '-B',
                        str(ROOT/'scripts/build_unified_service_v2.py'), '--output', str(package),
                        '--retained-runtime-archive',str(retained.resolve())], ROOT)
            if code:
                return code
        if not (package/RECIPE).is_file() or sha(package/RECIPE) != sha(ROOT/RECIPE):
            parser.error('This directory belongs to another release. Choose a new --package; existing data is retained.')
        return run([sys.executable, '-I', '-S', '-B', str(package/'setup_unified_runtime.py'),
                    '--runtime-archive', str(archive.resolve())], package)

    python = package / '.venv' / 'Scripts' / 'python.exe'
    if not python.is_file():
        parser.error('Install first: py -3.14 run_unified.py --install --runtime-archive <runtime.zip>')
    if not (package/RECIPE).is_file() or sha(package/RECIPE) != sha(ROOT/RECIPE):
        parser.error('Installed package differs from this checkout. Install into a new --package; do not overwrite existing data.')
    return run([str(python), str(package/'scripts/start_profiles_v36.py'), *launch_args], package)


if __name__ == '__main__':
    raise SystemExit(main())
