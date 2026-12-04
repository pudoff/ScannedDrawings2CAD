"""Install the exact unified Windows runtime offline; never start Web or a database."""
import argparse
import errno
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import venv
import zipfile

ROOT = Path(__file__).resolve().parent
PYTHON_VERSION = '3.14.6'
PAYLOAD_PREFIXES = ('runtime/algorithm-deps/', 'artifacts/service-runtime-v1/deps/',
                    'artifacts/cv-skeleton-runtime-v1/deps/', 'artifacts/service-postgres-v1/pgsql/',
                    'artifacts/models/')


def require_python():
    if (os.name != 'nt' or platform.python_implementation() != 'CPython'
            or platform.python_version() != PYTHON_VERSION or platform.machine() != 'AMD64'
            or sys.maxsize <= 2**32):
        raise RuntimeError('Use Windows x64 CPython 3.14.6 for this exact runtime.')


def inside(root, name):
    root = Path(root).absolute()
    if (not isinstance(name, str) or not name or ':' in name or '\\' in name
            or any(part in ('', '.', '..') for part in name.split('/'))):
        raise ValueError('Invalid runtime path: ' + str(name))
    reserved = {'CON', 'PRN', 'AUX', 'NUL'} | {prefix+str(i) for prefix in ('COM','LPT') for i in range(1,10)}
    if any(part.endswith((' ', '.')) or part.split('.')[0].upper() in reserved
           or any(ord(char) < 32 or char in '<>"|?*' for char in part) for part in name.split('/')):
        raise ValueError('Ambiguous Windows runtime path: '+name)
    path = root/name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Runtime path escapes destination')
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink() or getattr(ancestor, 'is_junction', lambda: False)():
            raise ValueError('Linked runtime path: ' + str(ancestor))
        if ancestor == root:
            break
    return path


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def matches(path, row):
    return path.is_file() and path.stat().st_size == row['size_bytes'] and digest(path) == row['sha256']


def checked_rows(root, rows):
    expected = {}
    for row in rows:
        name = row['path']
        path = inside(root, name)
        if (not name.startswith(PAYLOAD_PREFIXES) or name.casefold() in expected
                or type(row['size_bytes']) is not int or row['size_bytes'] < 0
                or not isinstance(row['sha256'], str) or len(row['sha256']) != 64
                or any(c not in '0123456789abcdef' for c in row['sha256'])):
            raise ValueError('Invalid or duplicate environment member: '+name)
        if path.exists() and not matches(path, row):
            raise ValueError('Existing runtime file differs; use a new empty release directory: '+name)
        expected[name.casefold()] = row
    if not expected:
        raise ValueError('Empty runtime payload')
    return expected


def _discard_created(root, name, identity):
    """Remove only our own incomplete publication, not an intervening replacement."""
    try:
        path = inside(root, name)
        current = path.stat()
    except (OSError, ValueError):
        return
    if (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino):
        path.unlink()


def _copy_exclusive(root, staged, row):
    destination = inside(root, row['path'])
    try:
        outgoing = destination.open('xb')
    except FileExistsError:
        if matches(destination, row):
            return False
        raise ValueError('Runtime destination changed during installation: '+row['path']) from None
    identity = os.fstat(outgoing.fileno())
    try:
        with outgoing, staged.open('rb') as incoming:
            shutil.copyfileobj(incoming, outgoing, length=1024*1024)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        if not matches(destination, row):
            raise ValueError('Installed runtime file differs: '+row['path'])
    except BaseException:
        outgoing.close()
        _discard_created(root, row['path'], identity)
        raise
    return True


def _publish_verified(root, stage, row):
    """Atomically publish a verified private inode without replacing a destination.

    Both paths belong to the same release directory. Removing the temporary
    name on stage cleanup leaves an independent final file with one link.
    Unsupported hard links fall back to the slower exclusive-copy route.
    """
    root, stage = Path(root).resolve(), Path(stage).resolve()
    if stage.parent != root or not stage.name.startswith('.unified-setup-'):
        raise ValueError('Private publication stage must be inside this release')
    staged = inside(stage, row['path'])
    identity = staged.stat()
    if not stat.S_ISREG(identity.st_mode) or identity.st_nlink != 1:
        raise ValueError('Private verified payload must have exactly one file link')
    destination = inside(root, row['path'])
    if destination.exists():
        if matches(destination, row):
            return False
        raise ValueError('Runtime destination changed during installation: '+row['path'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    inside(root, row['path'])
    try:
        os.link(staged, destination, follow_symlinks=False)
    except FileExistsError:
        if matches(inside(root, row['path']), row):
            return False
        raise ValueError('Runtime destination changed during installation: '+row['path']) from None
    except (OSError, NotImplementedError) as error:
        unsupported = {errno.EPERM, errno.EACCES, errno.EXDEV, errno.ENOSYS,
                       getattr(errno, 'ENOTSUP', -1), getattr(errno, 'EOPNOTSUPP', -1)}
        if (not isinstance(error, NotImplementedError) and error.errno not in unsupported
                and getattr(error, 'winerror', None) not in (1, 17, 50, 87, 1314)):
            raise
        return _copy_exclusive(root, staged, row)
    try:
        published = inside(root, row['path'])
        current = published.stat()
        if (current.st_dev, current.st_ino) != (identity.st_dev, identity.st_ino) or not matches(published, row):
            raise ValueError('Published runtime file differs: '+row['path'])
    except BaseException:
        _discard_created(root, row['path'], identity)
        raise
    return True


def install_archive(root, archive, specification, rows):
    """Verify the complete archive before creating any installed payload file."""
    root = Path(root).absolute()
    expected = checked_rows(root, rows)
    archive = Path(archive)
    installed = 0
    with archive.open('rb') as source:
        source.seek(0, os.SEEK_END)
        if source.tell() != specification['size_bytes']:
            raise ValueError('Runtime archive size differs from the release')
        source.seek(0)
        if hashlib.file_digest(source, 'sha256').hexdigest() != specification['sha256']:
            raise ValueError('Runtime archive SHA256 differs from the release')
        source.seek(0)
        # The same open archive is hashed and read, preventing a path replacement
        # between checksum verification and ZIP extraction.
        with zipfile.ZipFile(source) as bundle, tempfile.TemporaryDirectory(prefix='.unified-setup-', dir=root) as temp:
            stage = Path(temp).resolve()
            if not stage.is_relative_to(root.resolve()) or stage.parent != root.resolve():
                raise ValueError('Staging directory escapes release')
            entries = bundle.infolist()
            names = [entry.filename.casefold() for entry in entries]
            if len(set(names)) != len(names) or set(names) != set(expected):
                raise ValueError('Archive file list differs from the pinned payload')
            for entry in entries:
                inside(stage, entry.filename)
                row = expected[entry.filename.casefold()]
                file_type = stat.S_IFMT(entry.external_attr >> 16)
                if (entry.is_dir() or entry.flag_bits & 1 or file_type not in (0, stat.S_IFREG)
                        or entry.file_size != row['size_bytes']):
                    raise ValueError('Invalid archive member: '+entry.filename)
                destination = inside(stage, row['path'])
                destination.parent.mkdir(parents=True, exist_ok=True)
                remaining = row['size_bytes']
                with bundle.open(entry) as incoming, destination.open('xb') as outgoing:
                    while chunk := incoming.read(min(1024*1024, remaining+1)):
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise ValueError('Archive member exceeds its bound: '+entry.filename)
                        outgoing.write(chunk)
                if remaining or not matches(destination, row):
                    raise ValueError('Extracted runtime file differs: '+entry.filename)
            # Recheck all destinations after staging, before publication. Files
            # already installed with matching bytes are retained, never replaced.
            checked_rows(root, rows)
            for row in rows:
                installed += int(_publish_verified(root, stage, row))
    return installed


def environment():
    value = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        value.pop(name, None)
    value.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONIOENCODING='utf8')
    return value


def ensure_venv(root):
    root = Path(root).absolute()
    folder = inside(root, '.venv')
    python = inside(root, '.venv/Scripts/python.exe')
    created = not folder.exists()
    if created:
        venv.EnvBuilder(with_pip=False, clear=False, symlinks=False).create(folder)
    elif not python.is_file():
        raise ValueError('Existing .venv is incomplete; use a new release directory.')
    inside(root, '.venv/Scripts/python.exe')
    code = ('import json,platform,sys; print(json.dumps(dict(version=platform.python_version(),'
            'implementation=platform.python_implementation(),machine=platform.machine(),'
            'platform=sys.platform,prefix=sys.prefix,executable=sys.executable)))')
    result = subprocess.run([str(python), '-I', '-S', '-B', '-c', code], cwd=root, env=environment(),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    identity = json.loads(result.stdout)
    if (identity['version'] != PYTHON_VERSION or identity['implementation'] != 'CPython'
            or identity['machine'] != 'AMD64' or identity['platform'] != 'win32'
            or Path(identity['prefix']).resolve() != folder.resolve()
            or Path(identity['executable']).resolve() != python.resolve()):
        raise ValueError('Existing .venv does not match Windows x64 CPython 3.14.6 in this release.')
    return python, created


def load_api(root):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(root)/'src'))
    api = importlib.import_module('cad_recovery.unified_release_runtime_v1')
    if Path(api.__file__).resolve() != (Path(root)/'src/cad_recovery/unified_release_runtime_v1.py').resolve():
        raise RuntimeError('Runtime verification module was loaded from another checkout')
    return api


def install(root, archive=None, *, api=None):
    root = Path(root).absolute()
    require_python()
    api = api or load_api(root)
    distribution, index, _ = api.load_distribution(root)
    api.verify_source(root, index)
    rows = api.expected_environment(index)
    checked_rows(root, rows)
    missing = [row for row in rows if not inside(root, row['path']).is_file()]
    installed = 0
    if missing:
        specification = distribution['archive']
        name = specification['filename']
        if Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Invalid archive filename in distribution')
        archive = Path(archive) if archive is not None else inside(root, 'release-assets/'+name)
        if not archive.is_file():
            raise FileNotFoundError('Obtain the pinned '+name+' from the maintainer, then run '
                                   'setup_unified_runtime.py --runtime-archive <path>. No network download is performed.')
        print('Checking and installing the pinned offline runtime...', flush=True)
        installed = install_archive(root, archive, specification, rows)
    python, created = ensure_venv(root)
    print('Checking the unified release; Web and PostgreSQL are not started.', flush=True)
    subprocess.run([str(python), '-I', '-S', '-B', str(root/'scripts/check_unified_runtime_v1.py'), '--check'],
                   cwd=root, env=environment(), check=True)
    return dict(installed_environment_files=installed, venv_created=created, services_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-archive', type=Path)
    args = parser.parse_args()
    result = install(ROOT, args.runtime_archive)
    print('RUNTIME READY: '+json.dumps(result)+'. No services started. '
          'For the V36 Web candidate, run scripts/start_profiles_v36.py --check, then --open. '
          'Installation does not grant M6/M7 quality or delivery acceptance.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        print('UNIFIED SETUP FAILED: '+str(error), file=sys.stderr)
        sys.exit(1)
