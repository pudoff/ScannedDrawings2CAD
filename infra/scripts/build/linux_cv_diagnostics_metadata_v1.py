"""Service-only 6.1 metadata over exact 6.0; never regenerate numerical bindings."""
import argparse
from copy import deepcopy
import hashlib, json
from pathlib import Path
import shutil, sys

ROOT = Path('/app')
BASE_INDEX = 'e8a2ed37fa8d2256478af0b5788b673c07c0096197d17b3e13efe5c6289dd982'
VERSION = 'unified-runtime/6.1-cv-diagnostics-linux.1'
EXPECTED = {
    'configs/unified-numerical-v4.json': '1bf52406529b495af7473c26c32efea82517c8a0ce06739831a3b1c09ce392f5',
    'configs/unified-numerical-v5.json': '52c845e32aaccd9f6c1d091a8ed60061239e0ff2a1331110b25343254c108a6b',
    'configs/unified-numerical-v6.json': '9443df1147e63abaa3ebf7e3bdb749eb31d070469445e66b1dd9ca08bc2d6675',
}
FILES = {'src/cad_recovery/nested_cv_failure_v1.py', 'src/cad_recovery/unified_service_pipeline_v1.py',
         'src/cad_recovery/service_unified_v1/worker.py', 'src/cad_recovery/service_unified_v1/assets.py',
         'src/cad_recovery/service_unified_v1/api.py'}
sys.path[:0] = [str(ROOT/name) for name in ('src', 'scripts', 'runtime/algorithm-deps',
    'artifacts/service-runtime-v1/deps', 'artifacts/cv-skeleton-runtime-v1/deps')]

def require(value, message):
    if not value: raise ValueError(message)
def sha(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
def read(path): return json.loads(path.read_text('utf-8'))
def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream: stream.write(data)

def main(output, install):
    require(not output.exists(), 'New metadata destination required')
    parent_path = Path('/build-tools/parent-index.json')
    require(sha(parent_path) == sha(ROOT/'runtime/compact/index.json') == BASE_INDEX, 'Exact parent index required')
    parent = read(parent_path)
    require(parent['unified_release']['runtime_version'] == 'unified-runtime/6.0-defense-linux.1', 'Only 6.0 parent allowed')
    inputs_path = ROOT/'linux-cv-diagnostics-source-inputs-v1.json'; inputs = read(inputs_path)
    require(inputs['parent_index_sha256'] == BASE_INDEX and inputs['runtime_version'] == VERSION, 'Overlay parent/version differs')
    require(inputs['metadata_generator_sha256'] == sha(Path(__file__)), 'Metadata generator changed')
    overlay = {row['path']: row for row in inputs['files']}
    require(set(overlay) == FILES and len(overlay) == len(inputs['files']), 'Only five accepted service files allowed')
    parent_rows = {row['path']: row for row in parent['files']}
    require(len(parent_rows) == len(parent['files']), 'Duplicate parent source')
    for name, row in {**parent_rows, **overlay}.items():
        path = ROOT/name
        require(path.stat().st_size == row['size_bytes'] and sha(path) == row['sha256'], 'Parent/overlay bytes changed: '+name)
    from cad_recovery import compact_runtime_v1
    from cad_recovery.unified_contract_v4 import resolve_profile as selected
    from cad_recovery.unified_contract_v5 import resolve_profile as compact
    from cad_recovery.unified_contract_v6 import resolve_profile as defense
    from cad_recovery.retained_numerical_runtime_v1 import config
    require(compact_runtime_v1._active is None, 'No historical adapter activation')
    bindings = [selected(), compact(), defense()]
    for (name, expected), binding in zip(EXPECTED.items(), bindings, strict=True):
        require(binding == read(ROOT/name) and binding['sha256'] == expected, 'Numerical binding changed: '+name)
        for path, checksum in binding['code'].items():
            require(path not in overlay and sha(ROOT/path) == checksum, 'Service patch overlaps numerical closure: '+path)
    retained = config(ROOT)
    require(all(b['numerical_base_profile_sha256'] == retained['bindings']['c12']['sha256'] for b in bindings), 'C12 ancestry differs')
    release = read(ROOT/'configs/unified-release-v4.json'); release.update(runtime_version=VERSION)
    release['service'].update(diagnostic_transport='typed_current_retained_C12_failure/1.0', numerical_profiles_unchanged=True)
    release['rollback'].update(previous_runtime='unified-runtime/6.0-defense-linux.1',
        previous_image=inputs['base_image'], previous_source_index_sha256=BASE_INDEX)
    release['acceptance'].update(Web_integration_verified=False, release_integration_verified=False,
        quality_admitted=False, manual_CAD_verified=False,
        selection_decision='service_diagnostics_candidate_requires_HTTP_failure_delivery')
    recipe_path = 'configs/unified-cv-diagnostics-source-v1.json'
    recipe = dict(schema_version='service-only-source-overlay/1.0', parent_index_sha256=BASE_INDEX,
        parent_image=inputs['base_image'], runtime_version=VERSION, files=inputs['files'], numerical_profiles=EXPECTED,
        retained_C12_archive_unchanged=True, source_inputs_sha256=sha(inputs_path), producer_sha256=sha(Path(__file__)))
    generated = {'configs/unified-release-v4.json': encoded(release), recipe_path: encoded(recipe)}
    records = deepcopy(parent_rows)
    for name in FILES | {'linux-cv-diagnostics-source-inputs-v1.json'} | set(generated):
        data = generated.get(name)
        if data is None: data = (ROOT/name).read_bytes()
        records[name] = dict(path=name, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data),
                             kind='source', reasons=['explicit_service_cv_diagnostics_overlay'])
    changed = {name for name, row in records.items() if row != parent_rows.get(name)}
    require(changed == FILES | {'linux-cv-diagnostics-source-inputs-v1.json'} | set(generated), 'Unexpected source scope')
    for name in EXPECTED: require(records[name] == parent_rows[name], 'Numerical config bytes must remain indexed unchanged')
    index = deepcopy(parent)
    index.update(producer='linux_cv_diagnostics_metadata_v1/1.0', files=sorted(records.values(), key=lambda row: row['path']))
    index['unified_release']['runtime_version'] = VERSION; index['policy']['service_cv_failure_transport_changed'] = True
    index_bytes = encoded(index); index_sha = hashlib.sha256(index_bytes).hexdigest()
    trust = ('"""Generated service CV diagnostics trust; numerical identities unchanged."""\nINDEX_SHA256 = '+repr(index_sha)+'\n').encode()
    generated.update({'runtime/compact/index.json': index_bytes, 'src/cad_recovery/compact_trust_v1.py': trust})
    distribution = read(ROOT/'unified-runtime-distribution.json')
    distribution.update(runtime_version=VERSION, index_sha256=index_sha, trust_sha256=hashlib.sha256(trust).hexdigest(),
        release_contract_sha256=hashlib.sha256(generated['configs/unified-release-v4.json']).hexdigest())
    generated['unified-runtime-distribution.json'] = encoded(distribution)
    for name, data in generated.items(): write(output/'payload'/name, data)
    receipt = dict(status='SERVICE_ONLY_LINUX_METADATA_GENERATED_NOT_HTTP_ADMITTED', runtime_version=VERSION,
        index_sha256=index_sha, parent_index_sha256=BASE_INDEX, numerical_profiles=EXPECTED,
        retained_C12_sha256=retained['bindings']['c12']['sha256'], retained_archive=retained['archive'],
        retained_index=retained['index'], numerical_configuration_bytes_unchanged=True, numerical_code_bytes_unchanged=True,
        files=len(records), changed_indexed_files=sorted(changed), new_numerical_conversions=0)
    write(output/'metadata-receipt.json', encoded(receipt))
    if install:
        for name in generated: shutil.copyfile(output/'payload'/name, ROOT/name)
    print(json.dumps(receipt), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True); parser.add_argument('--install', action='store_true')
    args = parser.parse_args(); main(args.output, args.install)
