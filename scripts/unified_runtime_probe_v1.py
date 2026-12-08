"""Isolated installed-environment probe; numerical factories remain unchanged."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DEP_PATHS = ('artifacts/cv-skeleton-runtime-v1/deps',
             'artifacts/service-runtime-v1/deps', 'runtime/algorithm-deps')
sys.path[:0] = [str(ROOT/name) for name in DEP_PATHS]+[str(ROOT/'src'), str(ROOT/'scripts')]
from cad_recovery.candidate_runtime_binding_v1 import environment
from cad_recovery.unified_release_runtime_v1 import load_distribution,read_numerical


def imported_files():
    roots = [ROOT/name for name in DEP_PATHS]+[ROOT/'src', ROOT/'scripts']
    base = Path(sys.base_prefix).resolve()
    files = set()
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        candidates = [Path(filename)] if filename and not filename.startswith('<') else []
        candidates += [Path(p) for p in getattr(module, '__path__', [])]
        for candidate in candidates:
            path = candidate.resolve()
            if any(path.is_relative_to(folder) for folder in roots):
                if path.is_file():
                    files.add(path.relative_to(ROOT).as_posix())
            elif (path.is_relative_to(base) and 'site-packages' not in path.parts
                  and 'dist-packages' not in path.parts):
                continue  # CPython and its standard library are the explicit host prerequisite.
            else:
                raise ValueError('Import outside installed runtime/CPython: '+str(path))
    return sorted(files)


def main():
    _,_,release=load_distribution(ROOT)
    expected=read_numerical(ROOT)
    contracts={'unified-cad/2.0':'unified_contract_v2','unified-cad/4.0':'unified_contract_v4'}
    resolve_profile=importlib.import_module('cad_recovery.'+contracts[expected['schema_version']]).resolve_profile
    actual = resolve_profile()
    if actual != expected:
        raise ValueError('Frozen numerical binding changed in installed runtime')
    additional = {}
    for row in release.get('additional_numerical_profiles', []):
        allowed={('native_cad_compact_draft','configs/unified-numerical-v3.json','unified-cad/3.0'):'unified_contract_v3',
                 ('native_cad_compact_draft','configs/unified-numerical-v5.json','unified-cad/5.0'):'unified_contract_v5',
                 ('native_cad_defense_draft','configs/unified-numerical-v6.json','unified-cad/6.0'):'unified_contract_v6'}
        key=(row['profile_name'],row['path'],row['schema_version'])
        if key not in allowed:
            raise ValueError('Unknown additional numerical profile')
        compact_binding=importlib.import_module('cad_recovery.'+allowed[key]).resolve_profile
        value = compact_binding()
        if (value != json.loads((ROOT/row['path']).read_text('utf8'))
                or value['sha256'] != row['profile_sha256'] or value['schema_version'] != row['schema_version']):
            raise ValueError('Additional numerical binding changed in installed runtime')
        additional[value['name']] = value['sha256']
    # Import installed service/editor code without starting applications or
    # activating compact metadata adapters. Web wiring remains the M5 step.
    for name in ('cad_recovery.cad_editor_api_v1', 'cad_recovery.cad_editor_learning_v1',
                 'cad_recovery.unified_result_compat_v1'):
        importlib.import_module(name)
    files = imported_files()
    index = json.loads((ROOT/'runtime/compact/index.json').read_text('utf8'))
    pinned = {row['path'].casefold():row for row in index['files']}
    for name in files:
        row = pinned.get(name.casefold())
        if row is None or hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Imported file outside exact release index: '+name)
    from cad_recovery import compact_runtime_v1
    if compact_runtime_v1._active is not None:
        raise ValueError('Historical metadata adapters must remain inactive')
    print(json.dumps(dict(schema_version='unified-installed-probe/1.0',
        numerical_profile_sha256=actual['sha256'], environment=environment(),
        additional_numerical_profiles=additional,
        imported_files=files, imported_files_count=len(files),
        external_checkout_imports=0, compact_adapters_activated=False)))


if __name__ == '__main__':
    main()
