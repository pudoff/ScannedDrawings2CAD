"""Build a clean deterministic source package; install its pinned binary archive separately."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from cad_recovery.compact_runtime_v1 import MANAGED, inside

RECIPE = 'configs/unified-runtime-sources-v4.json'
ENVIRONMENT = 'configs/unified-environment-v1.json'
CONTRACT = 'configs/unified-release-v4.json'
NUMERICAL = 'configs/unified-numerical-v4.json'
INDEX = 'runtime/compact/index.json'
TRUST = 'src/cad_recovery/compact_trust_v1.py'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)+'\n').encode('utf8')


def build(root, output, *, retained_archive=None):
    root = Path(root).resolve()
    raw_output = Path(output).absolute()
    for ancestor in (raw_output, *raw_output.parents):
        if ancestor.is_symlink() or getattr(ancestor, 'is_junction', lambda: False)():
            raise ValueError('Linked package destination')
    output = raw_output.resolve()
    if output.exists() or root.is_relative_to(output):
        raise ValueError('A new destination outside source ancestors is required')
    if any(output.is_relative_to(root/name) for name in MANAGED):
        raise ValueError('Package destination must not modify managed source directories')
    recipe = read(inside(root, RECIPE))
    environment = read(inside(root, ENVIRONMENT))
    contract = read(inside(root, CONTRACT))
    numerical = read(inside(root, NUMERICAL))
    if (recipe['schema_version'] != 'unified-source-selection/1.0'
            or environment['schema_version'] != 'unified-environment/1.0'
            or contract['numerical']['profile_sha256'] != numerical['sha256']
            or recipe['numerical_profile_sha256'] != numerical['sha256']):
        raise ValueError('Source selection and numerical contract differ')
    records = {}
    sources = {}
    for row in recipe['files']:
        path = inside(root, row['path'])
        if row['path']=='runtime/retained-c12-runtime-v1.zip' and retained_archive is not None:
            path=Path(retained_archive).absolute()
            for ancestor in (path,*path.parents):
                if ancestor.is_symlink() or getattr(ancestor,'is_junction',lambda:False)():
                    raise ValueError('Linked retained-runtime archive')
        if (row['path'] in (INDEX, TRUST, RECIPE) or row['path'].casefold() in records
                or not row['reasons'] or path.stat().st_size != row['size_bytes'] or sha(path) != row['sha256']):
            raise ValueError('Source recipe differs: '+row['path'])
        records[row['path'].casefold()] = dict(path=row['path'], sha256=row['sha256'],
            size_bytes=row['size_bytes'], kind='source', reasons=row['reasons'])
        sources[row['path']]=path
    records[RECIPE.casefold()] = dict(path=RECIPE, sha256=sha(root/RECIPE),
        size_bytes=(root/RECIPE).stat().st_size, kind='source', reasons=['explicit_selection_and_exclusions'])
    sources[RECIPE]=inside(root,RECIPE)
    for row in environment['files']:
        inside(root, row['path'])
        allowed = ('runtime/algorithm-deps/', 'artifacts/service-runtime-v1/deps/',
                   'artifacts/cv-skeleton-runtime-v1/deps/', 'artifacts/service-postgres-v1/pgsql/',
                   'artifacts/models/')
        if not row['path'].startswith(allowed):
            raise ValueError('Non-binary-source path in environment catalog: '+row['path'])
        if row['path'].casefold() in records:
            raise ValueError('Environment/source collision: '+row['path'])
        records[row['path'].casefold()] = {**row, 'kind':'environment'}
    if len({r['path'].casefold() for r in environment['files']}) != len(environment['files']):
        raise ValueError('Repeated environment path')
    bindings = [numerical]
    additional = {}
    for entry in contract.get('additional_numerical_profiles', []):
        value = read(inside(root, entry['path']))
        if (value['name'] != entry['profile_name'] or value['sha256'] != entry['profile_sha256']
                or value['schema_version'] != entry['schema_version'] or value['name'] == numerical['name']
                or value['name'] in additional or value['selected_default_profile_sha256'] != numerical['sha256']):
            raise ValueError('Additional numerical contract differs')
        bindings.append(value)
        additional[value['name']] = value['sha256']
    for binding in bindings:
        for path, digest in binding['code'].items():
            row = records.get(path.casefold())
            if row is None or row['sha256'] != digest:
                raise ValueError('Numerical dependency omitted or changed: '+path)
    output.mkdir(parents=True, exist_ok=False)
    for row in records.values():
        if row['kind'] == 'environment':
            continue
        source, target = sources[row['path']], inside(output, row['path'])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(target) != row['sha256']:
            raise ValueError('Source changed while packaging: '+row['path'])
    index = dict(schema_version='compact-runtime/1.0', producer='build_unified_runtime_v2/1.0',
        files=sorted(records.values(), key=lambda row:row['path']),
        dependencies=environment['dependencies'], font=environment['font'],
        unified_release=dict(runtime_version=contract['runtime_version'],
            numerical_profile_sha256=numerical['sha256'], service_version=contract['service']['version']),
        policy=dict(strict_no_extra_managed_files=True, compact_adapters_must_remain_inactive=True,
            retained_C12_numerical_algorithms_unchanged=True, public_API_IO_identity_changed=True, Web_connected=False, quality_admitted=False))
    if additional:
        index['unified_release']['additional_numerical_profiles'] = additional
    (output/INDEX).parent.mkdir(parents=True, exist_ok=True)
    (output/INDEX).write_bytes(encoded(index))
    index_sha = sha(output/INDEX)
    (output/TRUST).write_bytes(('"""Generated runtime trust anchor; verify against the release record."""\n'
                               + 'INDEX_SHA256 = '+repr(index_sha)+'\n').encode('utf8'))
    distribution = dict(schema_version='unified-runtime-distribution/1.0',
        platform='Windows x64 CPython 3.14.6', runtime_version=contract['runtime_version'],
        release_contract_path=CONTRACT,numerical_configuration_path=NUMERICAL,
        numerical_profile_sha256=numerical['sha256'], index_sha256=index_sha,
        trust_sha256=sha(output/TRUST), release_contract_sha256=sha(output/CONTRACT),
        archive=environment['archive'], archive_files=len(environment['files']),
        publication_status='local_only', Web_connected=False, quality_admitted=False)
    if additional:
        distribution['additional_numerical_profiles'] = additional
    (output/'unified-runtime-distribution.json').write_bytes(encoded(distribution))
    # index/trust intentionally do not hash themselves. The external release
    # receipt pins both plus this distribution; no SHA is silently substituted.
    from cad_recovery.unified_release_runtime_v1 import load_distribution, verify_source
    _, checked, _ = load_distribution(output)
    verify_source(output, checked)
    return dict(schema_version='unified-source-build/1.0',
        source_files=sum(r['kind'] != 'environment' for r in records.values()),
        environment_files=len(environment['files']), numerical_profile_sha256=numerical['sha256'],
        index_sha256=index_sha, trust_sha256=distribution['trust_sha256'],
        distribution_sha256=sha(output/'unified-runtime-distribution.json'), services_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--retained-runtime-archive',type=Path)
    args = parser.parse_args()
    print(json.dumps(build(ROOT, args.output,retained_archive=args.retained_runtime_archive), sort_keys=True))


if __name__ == '__main__':
    main()
