"""One executable numerical identity; service identity is recorded separately."""
from copy import deepcopy
from pathlib import Path
from typing import Literal
from .unified_contract_v2 import NAME, ProcessingOptions as SelectedOptions
from .unified_contract_v3 import NAME as COMPACT_NAME
from .profile_contract_v9 import ProfileError
from .unified_release_runtime_v1 import load_distribution, read, digest, read_numerical, inside

ROOT = Path(__file__).resolve().parents[2]
LABEL = 'CAD · актуальный объединённый'
COMPACT_LABEL = 'CAD · компактный остаток'
DEFENSE_NAME = 'native_cad_defense_draft'
DEFENSE_LABEL = 'CAD · распознавание к защите'
NAMES = (NAME, COMPACT_NAME, DEFENSE_NAME)
LABELS = {NAME: LABEL, COMPACT_NAME: COMPACT_LABEL, DEFENSE_NAME: DEFENSE_LABEL}
COMPACT_CONFIG = 'configs/unified-numerical-v3.json'
PDF_LIMIT = 512 * 1024**2


class ProcessingOptions(SelectedOptions):
    profile: Literal['native_cad_unified_draft', 'native_cad_compact_draft', 'native_cad_defense_draft'] = NAME


def resolve_profile(name=NAME):
    if name not in NAMES:
        raise ProfileError('profile_unavailable', 'Historical profile is readable but requires its retained runtime')
    distribution, index, contract = load_distribution(ROOT)
    if name == NAME:
        value = read_numerical(ROOT)
        expected = contract['numerical']['profile_sha256']
    else:
        entries = [r for r in contract.get('additional_numerical_profiles', []) if r['profile_name'] == name]
        allowed={(COMPACT_NAME,COMPACT_CONFIG,'unified-cad/3.0'),
                 (COMPACT_NAME,'configs/unified-numerical-v5.json','unified-cad/5.0'),
                 (DEFENSE_NAME,'configs/unified-numerical-v6.json','unified-cad/6.0')}
        if len(entries) != 1 or (name,entries[0]['path'],entries[0]['schema_version']) not in allowed:
            raise ProfileError('profile_contract_changed', 'Compact profile not pinned in this release')
        selected=entries[0]['path']
        path = inside(ROOT, selected)
        rows = [r for r in index['files'] if r['path'] == selected]
        if len(rows) != 1 or digest(path) != rows[0]['sha256']:
            raise ProfileError('profile_contract_changed', 'Compact configuration bytes differ')
        value = read(path)
        expected = entries[0]['profile_sha256']
        if value.get('schema_version') != entries[0]['schema_version'] or value.get('selected_default_profile_sha256') != contract['numerical']['profile_sha256']:
            raise ProfileError('profile_contract_changed', 'Compact ancestor/schema differs')
    if value['name'] != name or value['sha256'] != expected:
        raise ProfileError('profile_contract_changed', 'Unified numerical binding differs')
    return deepcopy(value)


def validate_binding(name, binding):
    expected = resolve_profile(name)
    if binding != expected:
        raise ProfileError('profile_contract_changed', 'Queued numerical binding differs')
    return expected
