"""Independent signed service policy; the C12 numerical contract is unchanged."""
import hashlib
import platform
from pathlib import Path
import psycopg
from .dataset_layout_v1 import checked,read,encoded
from .publication_queue_v1 import POLICY
from .web_c12_profile_v1 import NAME,resolve_profile

ROOT=Path(__file__).resolve().parents[2]
REGISTRY=ROOT/'configs/service-publication-runtime-v1.json'
SOURCES=(
    'src/cad_recovery/publication_queue_v1.py',
    'src/cad_recovery/publication_runtime_v1.py',
    'src/cad_recovery/publication_service_v1.py',
    'scripts/run_profiles_v35.py',
    'scripts/start_profiles_v35.py',
)


def environment():
    return dict(python=platform.python_version(),psycopg=psycopg.__version__)


def resolve():
    registry=read(REGISTRY);base=resolve_profile(NAME)
    if (registry['schema_version']!='service-publication-runtime/1.0'
            or registry['base_profile_sha256']!=base['sha256']
            or registry['base_code']!=base['code'] or registry['policy']!=POLICY
            or set(registry['code'])!=set(SOURCES) or registry['environment']!=environment()
            or registry['production_admitted'] is not False):
        raise ValueError('Publication service runtime differs from frozen policy')
    for path,sha in {**registry['base_code'],**registry['code']}.items():
        checked(ROOT,dict(path=path,sha256=sha))
    return {**registry,'sha256':hashlib.sha256(encoded(registry)).hexdigest()}
