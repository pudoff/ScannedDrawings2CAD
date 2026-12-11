"""Generate new Linux release pins after verifying the exact 4.2 parent."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/app')
sys.path[:0] = [str(ROOT/p) for p in ('src', 'scripts', 'runtime/algorithm-deps',
    'artifacts/service-runtime-v1/deps', 'artifacts/cv-skeleton-runtime-v1/deps')]


def require(value, message):
    if not value:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)+'\n').encode()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(name):
    return json.loads((ROOT/name).read_text('utf8'))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)


def main(output):
    output = Path(output)
    inputs = read('linux-defense-source-inputs-v1.json')
    parent = read('configs/defense-parent-index-v1.json')
    require(sha(ROOT/'configs/defense-parent-index-v1.json') == inputs['parent_index_sha256'],
            'Qualified Linux parent index changed')
    overlay = {row['path']: row for row in inputs['files']}
    require(len(overlay) == len(inputs['files']), 'Duplicate overlay source')
    for row in overlay.values():
        path = ROOT/row['path']
        require(path.stat().st_size == row['size_bytes'] and sha(path) == row['sha256'],
                'Defense overlay changed: '+row['path'])
    for row in parent['files']:
        if row['path'] not in overlay:
            path = ROOT/row['path']
            require(path.stat().st_size == row['size_bytes'] and sha(path) == row['sha256'],
                    'Qualified parent file changed: '+row['path'])
    from cad_recovery import compact_runtime_v1
    require(compact_runtime_v1._active is None, 'Original outer metadata unexpectedly active')
    from cad_recovery.unified_contract_v4 import resolve_profile as selected
    from cad_recovery.unified_contract_v5 import resolve_profile as compact
    from cad_recovery.unified_contract_v6 import resolve_profile as defense
    from cad_recovery.retained_numerical_runtime_v1 import config
    retained = config(ROOT)
    default, residual, recognition = selected(), compact(), defense()
    require(recognition['definition']['postprocess']['components'],
            'No recognition component enabled: integration scaffold cannot be released')
    require(all(b['numerical_base_profile_sha256'] == retained['bindings']['c12']['sha256']
                for b in (default, residual, recognition)), 'Retained C12 ancestry differs')
    require(recognition['selected_default_profile_sha256'] == default['sha256']
            and recognition['compact_parent_profile_sha256'] == residual['sha256'],
            'Defense profile parent differs')
    additional = {residual['name']: residual['sha256'], recognition['name']: recognition['sha256']}
    generated = {'configs/unified-numerical-v4.json': encoded(default),
                 'configs/unified-numerical-v5.json': encoded(residual),
                 'configs/unified-numerical-v6.json': encoded(recognition)}
    release = read('configs/unified-release-v4.json')
    old_runtime = release['runtime_version']
    release.update(runtime_version='unified-runtime/6.0-defense-linux.1',
        numerical=dict(path='configs/unified-numerical-v4.json', profile_name=default['name'],
                       schema_version=default['schema_version'], profile_sha256=default['sha256']),
        additional_numerical_profiles=[dict(path='configs/unified-numerical-v5.json',
            profile_name=residual['name'], schema_version=residual['schema_version'], profile_sha256=residual['sha256']),
            dict(path='configs/unified-numerical-v6.json', profile_name=recognition['name'],
                 schema_version=recognition['schema_version'], profile_sha256=recognition['sha256'])])
    release['service'].update(additional_numerical_execution='retained_C12_compact_or_explicit_source_recovery',
                              defense_profile_opt_in=True)
    release['rollback'].update(previous_runtime=old_runtime, previous_image=inputs['base_image'],
        previous_source_index_sha256=inputs['parent_index_sha256'], previous_compose='compose.yaml',
        C12_profile_sha256=retained['bindings']['c12']['sha256'])
    release['acceptance'].update(Web_integration_verified=False, release_integration_verified=False,
                                 quality_admitted=False, manual_CAD_verified=False,
                                 selection_decision='candidate_requires_fresh_worker_and_CAD_qualification')
    generated['configs/unified-release-v4.json'] = encoded(release)
    names = {row['path'] for row in parent['files']} | set(overlay) | set(generated)
    names.add('linux-defense-source-inputs-v1.json')
    names -= {'runtime/compact/index.json', 'src/cad_recovery/compact_trust_v1.py', 'unified-runtime-distribution.json'}
    parent_rows = {row['path']: row for row in parent['files']}
    records = {}
    for name in sorted(names):
        if name in generated:
            data = generated[name]
            checksum, size = hashlib.sha256(data).hexdigest(), len(data)
        else:
            path = ROOT/name
            checksum, size = sha(path), path.stat().st_size
        old = parent_rows.get(name, {})
        environment = old.get('kind') == 'environment' or name.startswith('artifacts/models/')
        records[name] = dict(path=name, sha256=checksum, size_bytes=size,
            kind='environment' if environment else 'source',
            reasons=['unchanged_parent_native_environment'] if environment else ['explicit_defense_source_release'])
    recipe_path = 'configs/unified-runtime-sources-v6.json'
    recipe = dict(schema_version='unified-source-selection/1.0', producer='linux-defense-overlay/1.0',
                  numerical_profile_sha256=default['sha256'], additional_numerical_profiles=additional,
                  parent_image=inputs['base_image'], parent_index_sha256=inputs['parent_index_sha256'],
                  files=[{k:v for k,v in row.items() if k != 'kind'} for name,row in records.items()
                         if row['kind'] == 'source' and name != recipe_path],
                  retained_C12_archive_unchanged=True, original_native_environment_unchanged=True)
    generated[recipe_path] = encoded(recipe)
    records[recipe_path] = dict(path=recipe_path, sha256=hashlib.sha256(generated[recipe_path]).hexdigest(),
                               size_bytes=len(generated[recipe_path]), kind='source', reasons=['explicit_native_Linux_selection'])
    for binding in (default, residual, recognition):
        for name, checksum in binding['code'].items():
            require(name in records and records[name]['sha256'] == checksum,
                    'Numerical code omitted or changed: '+name)
    index = dict(schema_version='compact-runtime/1.0', producer='build_linux_defense_context_v1/1.0',
        dependencies=parent['dependencies'], font=parent['font'], files=sorted(records.values(), key=lambda r:r['path']),
        unified_release=dict(runtime_version=release['runtime_version'], service_version='V36',
            numerical_profile_sha256=default['sha256'], additional_numerical_profiles=additional,
            service_entrypoint='docker/unified_linux_service_v2.py'),
        policy=dict(strict_no_extra_managed_files=True, original_native_environment_unchanged=True,
                    original_C12_retained_in_separate_root=True, quality_admitted=False, Web_connected=True))
    index_bytes = encoded(index)
    index_sha = hashlib.sha256(index_bytes).hexdigest()
    trust = ('"""Generated native Linux defense release trust anchor."""\nINDEX_SHA256 = '+repr(index_sha)+'\n').encode()
    generated['runtime/compact/index.json'] = index_bytes
    generated['src/cad_recovery/compact_trust_v1.py'] = trust
    environment = read('configs/unified-environment-v1.json')
    distribution = dict(schema_version='unified-runtime-distribution/1.0', platform='linux/amd64',
        runtime_version=release['runtime_version'], index_sha256=index_sha,
        trust_sha256=hashlib.sha256(trust).hexdigest(),
        release_contract_sha256=hashlib.sha256(generated['configs/unified-release-v4.json']).hexdigest(),
        release_contract_path='configs/unified-release-v4.json', numerical_configuration_path='configs/unified-numerical-v4.json',
        numerical_profile_sha256=default['sha256'], additional_numerical_profiles=additional,
        archive=environment['archive'], archive_files=len(environment['files']),
        publication_status='local_only', Web_connected=True, quality_admitted=False)
    generated['unified-runtime-distribution.json'] = encoded(distribution)
    for name, data in generated.items():
        write(output/'payload'/name, data)
    require(compact_runtime_v1._active is None, 'Metadata generation activated old outer adapters')
    receipt = dict(status='NATIVE_LINUX_DEFENSE_METADATA_GENERATED_NOT_ADMITTED',
                   index_sha256=index_sha, numerical_profile_sha256=default['sha256'],
                   additional_numerical_profiles=additional, files=len(records),
                   parent_index_sha256=inputs['parent_index_sha256'],
                   retained_C12_sha256=retained['bindings']['c12']['sha256'], new_numerical_conversions=0)
    write(output/'metadata-receipt.json', encoded(receipt))
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
