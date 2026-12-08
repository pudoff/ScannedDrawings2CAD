"""Strict installed-package identity; never activates historical profile adapters."""
import ast
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .compact_runtime_v1 import MANAGED, inside, verify_files

SCHEMA = 'unified-runtime-distribution/1.0'
DISTRIBUTION = 'unified-runtime-distribution.json'
INDEX = 'runtime/compact/index.json'
TRUST = 'src/cad_recovery/compact_trust_v1.py'
CONTRACT = 'configs/unified-release-v2.json'
NUMERICAL = 'configs/unified-numerical-v2.json'
RETAINED_CONTRACT = 'configs/unified-release-v4.json'
RETAINED_NUMERICAL = 'configs/unified-numerical-v4.json'
ENVIRONMENT = 'configs/unified-environment-v1.json'
PYTHON_VERSION = '3.14.6'
DEP_PATHS = ('artifacts/cv-skeleton-runtime-v1/deps',
             'artifacts/service-runtime-v1/deps', 'runtime/algorithm-deps')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def release_paths(distribution):
    pair=(distribution.get('release_contract_path',CONTRACT),
          distribution.get('numerical_configuration_path',NUMERICAL))
    if pair not in ((CONTRACT,NUMERICAL),(RETAINED_CONTRACT,RETAINED_NUMERICAL)):
        raise ValueError('Unknown or mixed release configuration paths')
    return pair


def read_numerical(root):
    distribution,_,_=load_distribution(root)
    return read(inside(Path(root).resolve(),release_paths(distribution)[1]))


def require_python():
    if (os.name != 'nt' or platform.python_implementation() != 'CPython'
            or platform.python_version() != PYTHON_VERSION or platform.machine() != 'AMD64'
            or sys.maxsize <= 2**32):
        raise RuntimeError('This pinned runtime requires Windows x64 CPython '+PYTHON_VERSION)


def expected_environment(index):
    rows = [row for row in index['files'] if row['kind'] == 'environment'
            or row['path'].startswith('artifacts/models/')]
    allowed = ('runtime/algorithm-deps/', 'artifacts/service-runtime-v1/deps/',
               'artifacts/cv-skeleton-runtime-v1/deps/', 'artifacts/service-postgres-v1/pgsql/',
               'artifacts/models/')
    if any(not row['path'].startswith(allowed) for row in rows):
        raise ValueError('Non-environment path misclassified as a dependency')
    return rows


def _trust_value(path):
    tree = ast.parse(path.read_text('utf8'))
    statements = [n for n in tree.body if not (isinstance(n, ast.Expr)
                  and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
    if (len(statements) != 1 or not isinstance(statements[0], ast.Assign)
            or len(statements[0].targets) != 1 or not isinstance(statements[0].targets[0], ast.Name)
            or statements[0].targets[0].id != 'INDEX_SHA256'):
        raise ValueError('Unexpected runtime trust code')
    value = ast.literal_eval(statements[0].value)
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError('Invalid runtime trust SHA')
    return value


def load_distribution(root):
    root = Path(root).resolve()
    distribution = read(inside(root, DISTRIBUTION))
    if distribution.get('schema_version') != SCHEMA:
        raise ValueError('Unknown unified distribution')
    index = read(inside(root, INDEX))
    if (index.get('schema_version') != 'compact-runtime/1.0'
            or digest(root/INDEX) != distribution['index_sha256']
            or _trust_value(inside(root, TRUST)) != distribution['index_sha256']
            or digest(root/TRUST) != distribution['trust_sha256']):
        raise ValueError('Unified index/trust identity differs')
    rows = {r['path']: r for r in index['files']}
    contract_path,numerical_path=release_paths(distribution)
    contract = read(inside(root, contract_path))
    if (contract.get('schema_version') != 'unified-release/1.0'
            or digest(root/contract_path) != rows[contract_path]['sha256']
            or digest(root/contract_path) != distribution['release_contract_sha256']):
        raise ValueError('Unified release contract differs')
    numerical = read(inside(root, numerical_path))
    expected_schema='unified-cad/4.0' if numerical_path==RETAINED_NUMERICAL else 'unified-cad/2.0'
    if (digest(root/numerical_path) != rows[numerical_path]['sha256']
            or contract['numerical'].get('path')!=numerical_path or numerical.get('schema_version')!=expected_schema
            or numerical['sha256'] != contract['numerical']['profile_sha256']
            or numerical['sha256'] != distribution['numerical_profile_sha256']):
        raise ValueError('Numerical identity was relabelled')
    if index['unified_release']['numerical_profile_sha256'] != numerical['sha256']:
        raise ValueError('Index identifies another numerical profile')
    additional = {}
    for entry in contract.get('additional_numerical_profiles', []):
        retained_profiles={('native_cad_compact_draft','configs/unified-numerical-v5.json','unified-cad/5.0'),
                           ('native_cad_defense_draft','configs/unified-numerical-v6.json','unified-cad/6.0')}
        if numerical_path==RETAINED_NUMERICAL and (entry['profile_name'],entry['path'],entry['schema_version']) not in retained_profiles:
            raise ValueError('Unknown retained-release additional profile')
        path = inside(root, entry['path'])
        row = rows.get(entry['path'])
        value = read(path)
        if (row is None or digest(path) != row['sha256'] or value['name'] != entry['profile_name']
                or value['schema_version'] != entry['schema_version'] or value['sha256'] != entry['profile_sha256']
                or value.get('selected_default_profile_sha256') != numerical['sha256']
                or value['name'] in additional or value['name'] == numerical['name']):
            raise ValueError('Additional numerical identity differs')
        additional[value['name']] = value['sha256']
    if (distribution.get('additional_numerical_profiles', {}) != additional
            or index['unified_release'].get('additional_numerical_profiles', {}) != additional):
        raise ValueError('Additional numerical catalog differs')
    if numerical_path==RETAINED_NUMERICAL and contract['service'].get('integration_state')!='stage4_retained_C12_API_IO_guard':
        raise ValueError('Retained numerical release has no matching service integration')
    environment = read(inside(root, ENVIRONMENT))
    if (environment.get('schema_version') != 'unified-environment/1.0'
            or digest(root/ENVIRONMENT) != rows[ENVIRONMENT]['sha256']
            or distribution['runtime_version'] != contract['runtime_version']
            or index['unified_release']['runtime_version'] != contract['runtime_version']
            or index['unified_release']['service_version'] != contract['service']['version']
            or distribution['archive'] != environment['archive']
            or index['dependencies'] != environment['dependencies'] or index['font'] != environment['font']):
        raise ValueError('Release environment, service or runtime version differs')
    actual_environment = [{k:row[k] for k in ('path','sha256','size_bytes')} for row in expected_environment(index)]
    if (sorted(actual_environment,key=lambda r:r['path']) != sorted(environment['files'],key=lambda r:r['path'])
            or distribution['archive_files'] != len(actual_environment)):
        raise ValueError('Installed environment catalog differs')
    return distribution, index, contract


def verify_source(root, index):
    # Missing bundled models/dependencies are expected before installation.
    # All unexpected files still fail the original strict managed-root scan.
    bootstrap_index = {**index, 'files': [dict(row, kind='environment')
        if row['path'].startswith('artifacts/models/') else row for row in index['files']]}
    return verify_files(Path(root), bootstrap_index, full=False)


def verify_release(root, *, full=True):
    require_python()
    root = Path(root).resolve()
    distribution, index, contract = load_distribution(root)
    verified = verify_files(root, index, full=True) if full else verify_source(root, index)
    font = index.get('font')
    if font:
        path = Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts'/font['file']
        if not path.is_file() or digest(path) != font['sha256']:
            raise ValueError('Pinned Windows font differs: '+str(path))
    return dict(schema_version='unified-runtime-verification/1.0',
        runtime_index_sha256=distribution['index_sha256'],
        release_contract_sha256=distribution['release_contract_sha256'],
        numerical_profile_sha256=contract['numerical']['profile_sha256'],
        runtime_version=contract['runtime_version'], service_version=contract['service']['version'],
        files_verified=verified, full=full, compact_profile_adapters_activated=False,
        Web_connected=False, quality_admitted=False)


def child_environment():
    value = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME'):
        value.pop(key, None)
    value.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONIOENCODING='utf8')
    return value


def check(root):
    """Verify installed bytes, actual imports and PostgreSQL without starting services."""
    root = Path(root).resolve()
    before = verify_release(root)
    distribution,_,_=load_distribution(root)
    if release_paths(distribution)[1]==RETAINED_NUMERICAL:
        from .retained_numerical_runtime_v1 import prepare
        prepare(root)
    child = subprocess.run([sys.executable, '-I', '-S', '-B',
        str(root/'scripts/unified_runtime_probe_v1.py')], cwd=root, env=child_environment(),
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf8')
    probe = json.loads(child.stdout)
    if probe['numerical_profile_sha256'] != before['numerical_profile_sha256']:
        raise ValueError('Installed numerical probe differs')
    pg = root/'artifacts/service-postgres-v1/pgsql/bin/postgres.exe'
    version = subprocess.run([str(pg), '--version'], cwd=pg.parent, env=child_environment(),
                             check=True, capture_output=True, text=True, encoding='utf8').stdout.strip()
    after = verify_release(root)
    if after != before:
        raise ValueError('Runtime changed during preflight')
    return dict(before, probe=probe, postgres_version=version, services_started=False)


def run_numerical(root, source, output):
    """Validate complete release around an unmodified, isolated M3 conversion."""
    root = Path(root).resolve()
    output = Path(output).resolve()
    output.relative_to(root/'artifacts')
    if any(output.is_relative_to(root/name) for name in MANAGED):
        raise ValueError('Numerical output must not modify managed runtime directories')
    if output.name != 'output' or output.exists():
        raise ValueError('A new owned attempt/output path is required')
    source = Path(source).resolve()
    source_sha = digest(source)
    before = verify_release(root)
    distribution,_,_=load_distribution(root)
    retained=release_paths(distribution)[1]==RETAINED_NUMERICAL
    if retained:
        from .retained_numerical_runtime_v1 import prepare,workspace_location
        prepare(root);workspace_location(root,output)
    script='scripts/run_unified_candidate_v4.py' if retained else 'scripts/run_unified_candidate_v2.py'
    subprocess.run([sys.executable, '-I', '-S', '-B', str(root/script),
                    '--source', str(source), '--output', str(output)],
                   cwd=root, env=child_environment(), check=True)
    if verify_release(root) != before:
        raise ValueError('Runtime changed during conversion')
    result = read(output.parent/'unified-result.json')
    if (not result.get('complete') or result['profile_sha256'] != before['numerical_profile_sha256']
            or result['source_sha256'] != source_sha):
        raise ValueError('Unified child result differs from the installed numerical profile')
    if result['manifest']['path'] != 'result-manifest.json':
        raise ValueError('Unified child manifest must belong to this exact attempt')
    manifest = inside(output.parent, 'result-manifest.json')
    if digest(manifest) != result['manifest']['sha256']:
        raise ValueError('Unified child manifest changed')
    inventory = read(manifest)['inventory']
    expected = {row['path']:row for row in inventory}
    if len(expected) != len(inventory) or len({p.casefold() for p in expected}) != len(expected):
        raise ValueError('Duplicate sealed numerical artifact')
    actual = set()
    for folder, dirs, names in os.walk(output, followlinks=False):
        for name in dirs + names:
            path = Path(folder)/name
            inside(output.parent, path.relative_to(output.parent).as_posix())
        actual.update((Path(folder)/name).relative_to(output.parent).as_posix() for name in names)
    if actual != set(expected):
        raise ValueError('Sealed numerical artifact inventory changed')
    for name, row in expected.items():
        if not name.startswith('output/'):
            raise ValueError('Numerical artifact must be inside owned output')
        path = inside(output.parent, name)
        if path.stat().st_size != row['size_bytes'] or digest(path) != row['sha256']:
            raise ValueError('Sealed numerical artifact changed: '+name)
    report = read(output/'report.json')
    if report['source_sha256'] != source_sha or report['processing_profile'] != read_numerical(root):
        raise ValueError('Numerical report identity differs')
    if digest(source) != source_sha or digest(manifest) != result['manifest']['sha256']:
        raise ValueError('Source or manifest changed during runtime verification')
    receipt = dict(schema_version='unified-runtime-execution/1.0', runtime=before,
        numerical_result_sha256=digest(output.parent/'unified-result.json'),
        numerical_manifest=result['manifest'], complete=True, Web_connected=False)
    target = output.parent/'unified-runtime-result.json'
    with target.open('x', encoding='utf8') as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.write('\n')
    return receipt
