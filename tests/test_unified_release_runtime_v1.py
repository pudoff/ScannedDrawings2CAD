"""Installed byte integrity and execution receipts, without launching a service."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cad_recovery import compact_runtime_v1 as compact
from cad_recovery import unified_release_runtime_v1 as release

NUMERICAL_SHA = 'a' * 64


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n', encoding='utf8')


def publish_metadata(state, *, index=None, trust_text=None):
    contract=release.read(state.root/release.CONTRACT)
    environment=release.read(state.root/release.ENVIRONMENT)
    if index is None:
        index = dict(schema_version='compact-runtime/1.0', font=environment['font'], dependencies=environment['dependencies'],
                     unified_release={'numerical_profile_sha256':NUMERICAL_SHA,
                        'runtime_version':contract['runtime_version'],'service_version':contract['service']['version']},
                     files=[dict(path=name, sha256=release.digest(state.root/name),
                                 size_bytes=(state.root/name).stat().st_size, kind=kind)
                            for name, kind in state.payload.items()])
    write_json(state.root/release.INDEX, index)
    index_sha = release.digest(state.root/release.INDEX)
    trust = state.root/release.TRUST
    trust.parent.mkdir(parents=True, exist_ok=True)
    trust.write_text(trust_text or 'INDEX_SHA256 = '+repr(index_sha)+'\n', encoding='utf8')
    distribution = dict(schema_version=release.SCHEMA, index_sha256=index_sha,
                        trust_sha256=release.digest(trust), numerical_profile_sha256=NUMERICAL_SHA,
                        runtime_version=contract['runtime_version'],archive=environment['archive'],
                        archive_files=len(environment['files']),
                        release_contract_sha256=release.digest(state.root/release.CONTRACT))
    write_json(state.root/release.DISTRIBUTION, distribution)
    state.index = index
    return distribution


@pytest.fixture
def installed(tmp_path, monkeypatch):
    state = SimpleNamespace(root=tmp_path/'release', source_code='src/cad_recovery/engine.py',
                            environment='runtime/algorithm-deps/native.bin',
                            model='artifacts/models/ocr.onnx')
    state.payload = {state.source_code:'runtime', state.environment:'environment',
                     state.model:'runtime', release.CONTRACT:'runtime', release.NUMERICAL:'runtime',
                     release.ENVIRONMENT:'runtime'}
    for name in (state.source_code, state.environment, state.model):
        path = state.root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(('pinned '+name).encode())
    write_json(state.root/release.CONTRACT, dict(schema_version='unified-release/1.0', runtime_version='test/1',
        service={'version':'V36'}, numerical={'profile_sha256':NUMERICAL_SHA,'path':release.NUMERICAL}))
    write_json(state.root/release.NUMERICAL, {'sha256':NUMERICAL_SHA,'schema_version':'unified-cad/2.0'})
    write_json(state.root/release.ENVIRONMENT,dict(schema_version='unified-environment/1.0',
        archive=dict(filename='runtime.zip',sha256='c'*64,size_bytes=7),dependencies={},font=None,
        files=[dict(path=name,sha256=release.digest(state.root/name),size_bytes=(state.root/name).stat().st_size)
               for name in (state.environment,state.model)]))
    publish_metadata(state)
    monkeypatch.setattr(release, 'require_python', lambda: None)
    return state


def test_full_check_reads_bytes_without_activating_profile_factories(installed, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('A metadata-only check activated executable historical profile adapters')
    monkeypatch.setattr(compact, 'activate', forbidden)
    monkeypatch.setattr(compact, 'resolve', forbidden)
    checked = release.verify_release(installed.root)
    assert checked['files_verified'] == len(installed.payload)
    assert checked['numerical_profile_sha256'] == NUMERICAL_SHA
    assert checked['full'] is True
    assert checked['compact_profile_adapters_activated'] is False
    assert checked['Web_connected'] is False


@pytest.mark.parametrize('which', ['source_code', 'environment', 'model'])
def test_full_check_rejects_modified_installed_payload(installed, which):
    path = installed.root/getattr(installed, which)
    old = path.read_bytes()
    path.write_bytes(b'X'+old[1:])  # Same length still has to fail SHA verification.
    with pytest.raises(ValueError, match='Runtime identity differs'):
        release.verify_release(installed.root)


def test_bootstrap_permits_missing_models_and_dependencies_but_full_check_does_not(installed):
    (installed.root/installed.model).unlink()
    (installed.root/installed.environment).unlink()
    assert release.verify_release(installed.root, full=False)['full'] is False
    with pytest.raises(ValueError, match='Runtime identity differs'):
        release.verify_release(installed.root)


@pytest.mark.parametrize('full', [False, True])
@pytest.mark.parametrize('name', ['src/rogue.py', 'runtime/algorithm-deps/extra.dll', 'artifacts/models/other.onnx'])
def test_no_extra_managed_files_even_during_bootstrap(installed, full, name):
    path = installed.root/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'unlisted')
    with pytest.raises(ValueError, match='Unexpected runtime file'):
        release.verify_release(installed.root, full=full)


def test_missing_source_is_not_allowed_during_bootstrap(installed):
    (installed.root/installed.source_code).unlink()
    with pytest.raises(ValueError, match='Runtime identity differs'):
        release.verify_release(installed.root, full=False)


@pytest.mark.parametrize('bad_path', ['../outside.py', '/outside.py', 'C:/outside.py', 'src/../outside.py', 'src\\outside.py'])
def test_signed_inventory_still_rejects_escaping_or_ambiguous_paths(installed, bad_path):
    index = deepcopy(installed.index)
    index['files'].append(dict(path=bad_path, sha256='b'*64, size_bytes=1, kind='environment'))
    publish_metadata(installed, index=index)
    with pytest.raises(ValueError, match='Invalid compact path|Non-environment path|Installed environment catalog'):
        release.verify_release(installed.root, full=False)


def test_case_aliases_cannot_create_two_owners_for_one_payload(installed):
    index = deepcopy(installed.index)
    duplicate = deepcopy(index['files'][0])
    duplicate['path'] = duplicate['path'].upper()
    index['files'].append(duplicate)
    publish_metadata(installed, index=index)
    with pytest.raises(ValueError, match='Duplicate compact destination'):
        release.verify_release(installed.root)


@pytest.mark.parametrize('damage', ['trust', 'index', 'distribution_schema', 'contract', 'numerical'])
def test_metadata_is_bound_to_the_distribution_and_trust(installed, damage):
    if damage == 'trust':
        (installed.root/release.TRUST).write_text('INDEX_SHA256 = '+repr('b'*64)+'\n', encoding='utf8')
    elif damage == 'index':
        index = deepcopy(installed.index)
        index['unexpected_mutation'] = True
        write_json(installed.root/release.INDEX, index)
    elif damage == 'distribution_schema':
        path = installed.root/release.DISTRIBUTION
        value = release.read(path)
        value['schema_version'] = 'future/99'
        write_json(path, value)
    elif damage == 'contract':
        path = installed.root/release.CONTRACT
        value = release.read(path)
        value['runtime_version'] = 'tampered/2'
        write_json(path, value)
    else:
        write_json(installed.root/release.NUMERICAL, {'sha256':'b'*64})
        publish_metadata(installed)
    with pytest.raises(ValueError):
        release.verify_release(installed.root)


def test_trust_is_parsed_not_executed_even_when_distribution_hash_matches(installed):
    marker = installed.root/'trust-code-executed'
    code = ('INDEX_SHA256 = '+repr(release.digest(installed.root/release.INDEX))+'\n'
            'from pathlib import Path\nPath('+repr(str(marker))+').write_text("executed")\n')
    publish_metadata(installed, index=installed.index, trust_text=code)
    with pytest.raises(ValueError, match='Unexpected runtime trust code'):
        release.verify_release(installed.root)
    assert not marker.exists()


@pytest.mark.parametrize('damage',['runtime_version','archive','archive_files','index_runtime',
                                  'index_service','dependencies','environment_schema','catalog_hash'])
def test_distribution_service_version_and_binary_archive_cannot_drift(installed,damage):
    if damage in ('runtime_version','archive','archive_files'):
        path=installed.root/release.DISTRIBUTION
        value=release.read(path)
        if damage=='runtime_version':value['runtime_version']='other/2'
        elif damage=='archive':value['archive']['sha256']='e'*64
        else:value['archive_files']+=1
        write_json(path,value)
    elif damage in ('index_runtime','index_service','dependencies'):
        index=deepcopy(installed.index)
        if damage=='index_runtime':index['unified_release']['runtime_version']='other/2'
        elif damage=='index_service':index['unified_release']['service_version']='other/V99'
        else:index['dependencies']={'foreign-package':'99'}
        publish_metadata(installed,index=index)
    else:
        path=installed.root/release.ENVIRONMENT
        value=release.read(path)
        if damage=='environment_schema':value['schema_version']='unknown/99'
        else:value['files'][0]['sha256']='f'*64
        write_json(path,value)
        publish_metadata(installed)
    with pytest.raises(ValueError,match='Release environment|Installed environment catalog'):
        release.verify_release(installed.root,full=False)


@pytest.mark.parametrize('change', ['os', 'implementation', 'version', 'machine', 'bits'])
def test_python_pin_is_exact(monkeypatch, change):
    values = dict(os='nt', implementation='CPython', version='3.14.6', machine='AMD64', bits=2**63-1)
    values[change] = dict(os='posix', implementation='PyPy', version='3.14.7', machine='ARM64', bits=2**31-1)[change]
    monkeypatch.setattr(release, 'os', SimpleNamespace(name=values['os']))
    monkeypatch.setattr(release, 'platform', SimpleNamespace(python_implementation=lambda:values['implementation'],
        python_version=lambda:values['version'], machine=lambda:values['machine']))
    monkeypatch.setattr(release, 'sys', SimpleNamespace(maxsize=values['bits']))
    with pytest.raises(RuntimeError, match='Windows x64 CPython 3.14.6'):
        release.require_python()


def test_child_environment_does_not_inherit_external_python_packages(monkeypatch):
    monkeypatch.setenv('PYTHONPATH', '/foreign/src')
    monkeypatch.setenv('PYTHONHOME', '/foreign/python')
    env = release.child_environment()
    assert 'PYTHONPATH' not in env and 'PYTHONHOME' not in env
    assert env['PYTHONDONTWRITEBYTECODE'] == '1' and env['PYTHONNOUSERSITE'] == '1'


def test_preflight_runs_isolated_probe_and_postgres_version_only(installed, monkeypatch):
    calls=[]
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        if argv[-1] == '--version':
            return SimpleNamespace(stdout='postgres (PostgreSQL) 17.6\n')
        assert argv[1:4] == ['-I', '-S', '-B']
        return SimpleNamespace(stdout=json.dumps({'numerical_profile_sha256':NUMERICAL_SHA}))
    monkeypatch.setattr(release.subprocess, 'run', run)
    result = release.check(installed.root)
    assert result['services_started'] is False
    assert len(calls) == 2 and calls[1][0][-1] == '--version'
    assert all(call[1]['check'] for call in calls)
    assert not any('initdb' in ' '.join(map(str, call[0])) for call in calls)


@pytest.fixture
def numerical_child(installed, monkeypatch):
    source = installed.root/'inputs/source.png'
    source.parent.mkdir()
    source.write_bytes(b'original scan')
    state = SimpleNamespace(release=installed, source=source, output=installed.root/'artifacts/attempt/output',
                            mutate=None, calls=[])
    def run(argv, **kwargs):
        state.calls.append((argv,kwargs))
        assert argv[1:4] == ['-I', '-S', '-B']
        assert argv[-4:] == ['--source', str(source.resolve()), '--output', str(state.output.resolve())]
        state.output.mkdir(parents=True)
        (state.output/'page-001.dxf').write_bytes(b'checked DXF bytes')
        write_json(state.output/'report.json',dict(source_sha256=release.digest(source),
                   processing_profile=release.read(installed.root/release.NUMERICAL)))
        records=[dict(path='output/'+name,sha256=release.digest(state.output/name),
                      size_bytes=(state.output/name).stat().st_size) for name in ('page-001.dxf','report.json')]
        manifest=state.output.parent/'result-manifest.json'
        write_json(manifest,dict(schema_version='service-result/2.0',summary={},files=records,inventory=records))
        result=dict(complete=True,profile_sha256=NUMERICAL_SHA,source_sha256=release.digest(source),
                    manifest=dict(path='result-manifest.json',sha256=release.digest(manifest)))
        write_json(state.output.parent/'unified-result.json',result)
        if state.mutate:
            state.mutate()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(release.subprocess, 'run', run)
    return state


def test_runtime_receipt_requires_verified_child_and_retains_numerical_identity(numerical_child):
    state=numerical_child
    result=release.run_numerical(state.release.root,state.source,state.output)
    assert len(state.calls)==1
    assert result['complete'] is True and result['Web_connected'] is False
    assert result['runtime']['numerical_profile_sha256']==NUMERICAL_SHA
    assert result==release.read(state.output.parent/'unified-runtime-result.json')


def test_new_release_final_report_uses_selected_configuration_not_retained_v2(numerical_child,monkeypatch):
    state=numerical_child;installed=state.release
    # Keep both real, different old/new files, as the shipped package does.
    old_contract=release.read(installed.root/release.CONTRACT)
    old_numerical=release.read(installed.root/release.NUMERICAL)
    new_numerical={**old_numerical,'schema_version':'unified-cad/4.0','retained_runtime':True}
    new_contract=deepcopy(old_contract)
    new_contract['numerical']['path']=release.RETAINED_NUMERICAL
    new_contract['service']['integration_state']='stage4_retained_C12_API_IO_guard'
    write_json(installed.root/release.RETAINED_CONTRACT,new_contract)
    write_json(installed.root/release.RETAINED_NUMERICAL,new_numerical)
    installed.payload.update({release.RETAINED_CONTRACT:'runtime',release.RETAINED_NUMERICAL:'runtime'})
    distribution=publish_metadata(installed)
    distribution.update(release_contract_path=release.RETAINED_CONTRACT,numerical_configuration_path=release.RETAINED_NUMERICAL,
        release_contract_sha256=release.digest(installed.root/release.RETAINED_CONTRACT))
    write_json(installed.root/release.DISTRIBUTION,distribution)
    from cad_recovery import retained_numerical_runtime_v1 as runtime
    monkeypatch.setattr(runtime,'prepare',lambda root:None)
    monkeypatch.setattr(runtime,'workspace_location',lambda root,path:path)
    child=release.subprocess.run
    def selected_child(*args,**kwargs):
        result=child(*args,**kwargs)
        report=release.read(state.output/'report.json');report['processing_profile']=new_numerical
        write_json(state.output/'report.json',report)
        manifest=release.read(state.output.parent/'result-manifest.json')
        row=next(r for r in manifest['inventory'] if r['path']=='output/report.json')
        row.update(sha256=release.digest(state.output/'report.json'),size_bytes=(state.output/'report.json').stat().st_size)
        write_json(state.output.parent/'result-manifest.json',manifest)
        receipt=release.read(state.output.parent/'unified-result.json')
        receipt['manifest']['sha256']=release.digest(state.output.parent/'result-manifest.json')
        write_json(state.output.parent/'unified-result.json',receipt)
        return result
    monkeypatch.setattr(release.subprocess,'run',selected_child)
    result=release.run_numerical(installed.root,state.source,state.output)
    assert result['complete'] and state.calls[0][0][4].endswith('run_unified_candidate_v4.py')
    assert release.read(installed.root/release.NUMERICAL)==old_numerical


def test_changed_runtime_after_child_prevents_success_receipt(numerical_child):
    state=numerical_child
    state.mutate=lambda:(state.release.root/state.release.source_code).write_bytes(b'changed source')
    with pytest.raises(ValueError,match='Runtime identity differs'):
        release.run_numerical(state.release.root,state.source,state.output)
    assert not (state.output.parent/'unified-runtime-result.json').exists()


def test_new_resealed_release_during_conversion_is_not_accepted(numerical_child):
    state=numerical_child
    def mutate():
        (state.release.root/state.release.source_code).write_bytes(b'new release source')
        publish_metadata(state.release)
    state.mutate=mutate
    with pytest.raises(ValueError,match='Runtime changed during conversion'):
        release.run_numerical(state.release.root,state.source,state.output)
    assert not (state.output.parent/'unified-runtime-result.json').exists()


@pytest.mark.parametrize('bad_output', ['other-name', '../outside/output', 'src/attempt/output',
    'configs/attempt/output', 'runtime/attempt/output', 'artifacts/models/attempt/output',
    'artifacts/service-runtime-v1/deps/attempt/output', 'artifacts/service-postgres-v1/pgsql/attempt/output'])
def test_numerical_output_guard_precedes_child(installed, monkeypatch, bad_output):
    def fail(*args,**kwargs):
        pytest.fail('Invalid output reached child execution')
    monkeypatch.setattr(release.subprocess,'run',fail)
    with pytest.raises(ValueError):
        release.run_numerical(installed.root,installed.root/'missing.png',installed.root/bad_output)


def test_changed_output_after_child_prevents_runtime_receipt(numerical_child):
    state=numerical_child
    state.mutate=lambda:(state.output/'page-001.dxf').write_bytes(b'tampered DXF')
    with pytest.raises(ValueError):
        release.run_numerical(state.release.root,state.source,state.output)
    assert not (state.output.parent/'unified-runtime-result.json').exists()


def test_child_manifest_cannot_escape_owned_attempt(numerical_child):
    state=numerical_child
    def mutate():
        outside=state.release.root/'foreign-manifest.json'
        outside.write_bytes((state.output.parent/'result-manifest.json').read_bytes())
        result=release.read(state.output.parent/'unified-result.json')
        result['manifest']['path']='../foreign-manifest.json'
        write_json(state.output.parent/'unified-result.json',result)
    state.mutate=mutate
    with pytest.raises(ValueError):
        release.run_numerical(state.release.root,state.source,state.output)
    assert not (state.output.parent/'unified-runtime-result.json').exists()


def test_changed_scan_after_child_prevents_runtime_receipt(numerical_child):
    state=numerical_child
    state.mutate=lambda:state.source.write_bytes(b'replaced scan')
    with pytest.raises(ValueError):
        release.run_numerical(state.release.root,state.source,state.output)
    assert not (state.output.parent/'unified-runtime-result.json').exists()


@pytest.mark.parametrize('damage', ['extra_file', 'duplicate_row', 'case_alias', 'relabelled_report'])
def test_sealed_child_inventory_and_report_are_checked_not_just_manifest_hash(numerical_child, damage):
    state=numerical_child
    def mutate():
        path=state.output.parent/'result-manifest.json'
        manifest=release.read(path)
        if damage=='extra_file':
            (state.output/'unexpected.dxf').write_bytes(b'not sealed')
        elif damage in ('duplicate_row','case_alias'):
            duplicate=deepcopy(manifest['inventory'][0])
            if damage=='case_alias':
                duplicate['path']=duplicate['path'].upper()
            manifest['inventory'].append(duplicate)
        else:
            report=release.read(state.output/'report.json')
            report['processing_profile']={'sha256':'b'*64}
            write_json(state.output/'report.json',report)
            for row in manifest['inventory']:
                if row['path']=='output/report.json':
                    row.update(sha256=release.digest(state.output/'report.json'),
                               size_bytes=(state.output/'report.json').stat().st_size)
        write_json(path,manifest)
        result_path=state.output.parent/'unified-result.json'
        result=release.read(result_path)
        result['manifest']['sha256']=release.digest(path)
        write_json(result_path,result)
    state.mutate=mutate
    with pytest.raises(ValueError):
        release.run_numerical(state.release.root,state.source,state.output)
    assert not (state.output.parent/'unified-runtime-result.json').exists()
