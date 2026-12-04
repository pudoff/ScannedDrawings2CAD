"""One executable numerical identity; service identity is recorded separately."""
from copy import deepcopy
from pathlib import Path
from .unified_contract_v1 import NAME, ProcessingOptions
from .profile_contract_v9 import ProfileError
from .unified_release_runtime_v1 import load_distribution, read, NUMERICAL

ROOT = Path(__file__).resolve().parents[2]
LABEL = 'CAD · актуальный объединённый'
PDF_LIMIT = 512 * 1024**2


def resolve_profile(name=NAME):
    if name != NAME:
        raise ProfileError('profile_unavailable', 'Historical profile is readable but requires its retained runtime')
    distribution, _, contract = load_distribution(ROOT)
    value = read(ROOT/NUMERICAL)
    if value['name'] != NAME or value['sha256'] != contract['numerical']['profile_sha256']:
        raise ProfileError('profile_contract_changed', 'Unified numerical binding differs')
    return deepcopy(value)


def validate_binding(name, binding):
    expected = resolve_profile(name)
    if binding != expected:
        raise ProfileError('profile_contract_changed', 'Queued numerical binding differs')
    return expected
