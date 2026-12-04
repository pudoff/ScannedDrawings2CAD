"""Local import closure and observed-worker checks; no numerical algorithms."""
import importlib
import importlib.metadata
import platform
import sys
from pathlib import Path
from .dataset_layout_v1 import digest, checked
from .demo_runtime_closure_v1 import static_closure

MODULES = {'numpy':'numpy', 'cv2':None, 'scipy':'scipy', 'skimage':'scikit-image',
    'PIL':'Pillow', 'fitz':'PyMuPDF', 'ezdxf':'ezdxf', 'rapidocr':'rapidocr',
    'onnxruntime':'onnxruntime', 'pydantic':'pydantic', 'fastapi':'fastapi',
    'uvicorn':'uvicorn', 'psycopg':'psycopg'}


def environment():
    versions = {}
    for name, distribution in MODULES.items():
        module = importlib.import_module(name)
        versions[name] = (importlib.metadata.version(distribution) if distribution
            else str(module.__version__))
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
        machine=platform.machine(), platform=sys.platform, dependencies=versions)


def required_paths(root, roots, numerical_code):
    closure, _ = static_closure(Path(root), roots)
    return set(numerical_code) | closure


def verify(root, registry, *, numerical_code, roots):
    if registry['roots'] != list(roots):
        raise ValueError('Runtime entry points differ')
    expected = required_paths(root, roots, numerical_code)
    if set(registry['code']) != expected:
        raise ValueError('Runtime local import closure incomplete or changed')
    for path, sha in numerical_code.items():
        if registry['code'][path] != sha:
            raise ValueError('Numerical ancestor file differs: '+path)
    for path, sha in registry['code'].items():
        checked(Path(root), dict(path=path, sha256=sha))
    if environment() != registry['environment']:
        raise ValueError('Runtime Python or dependency versions differ')
    return dict(local_closure_verified=True, code_files=len(expected),
        environment=registry['environment'], numerical_code_unchanged=True)


def observed(root, code, *, modules=None):
    """Fail on late local imports outside the manifest; do not silently add them.

    Third-party files in .venv/runtime deps are version-checked separately.
    This receipt is local Python coverage, not a hermetic OS/DLL attestation.
    """
    root = Path(root).resolve()
    selected = {}
    for name, module in (sys.modules if modules is None else modules).copy().items():
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            continue
        local = relative.startswith(('src/', 'scripts/')) or relative in code
        if not local:
            continue
        if path.suffix == '.pyc':
            raise ValueError('Unverifiable local bytecode import: '+relative)
        if path.suffix != '.py':
            continue
        if relative not in code:
            raise ValueError('Observed local import outside runtime binding: '+relative)
        actual = digest(path)
        if actual != code[relative]:
            raise ValueError('Observed local import changed: '+relative)
        selected.setdefault(relative, dict(path=relative, sha256=actual, modules=[]))['modules'].append(name)
    return sorted(selected.values(), key=lambda row:row['path'])
