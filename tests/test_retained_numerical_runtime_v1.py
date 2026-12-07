from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import pytest
from cad_recovery import retained_numerical_runtime_v1 as runtime
from cad_recovery.dataset_layout_v1 import encoded


def sha(data):return hashlib.sha256(data).hexdigest()


def binding(body):return {**body,'sha256':sha(encoded(body))}


def fixture(root):
    code=b'VALUE = 1\n';path='src/example.py';code_map={path:sha(code)}
    c12=binding(dict(schema_version='processing-profile/dch/12.0',name='c12',code=code_map))
    default=binding(dict(schema_version='unified-cad/2.0',name='native_cad_unified_draft',code=code_map,numerical_base_profile_sha256=c12['sha256']))
    compact=binding(dict(schema_version='unified-cad/3.0',name='native_cad_compact_draft',code=code_map,numerical_base_profile_sha256=c12['sha256'],selected_default_profile_sha256=default['sha256']))
    index_name='runtime/compact/index.json';trust_name='src/cad_recovery/compact_trust_v1.py';dist_name='unified-runtime-distribution.json'
    index=encoded(dict(schema_version='compact-runtime/1.0',files=[dict(path=path,sha256=sha(code),size_bytes=len(code),kind='source')]))
    trust=('INDEX_SHA256 = '+repr(sha(index))+'\n').encode()
    distribution=encoded(dict(index_sha256=sha(index),trust_sha256=sha(trust)))
    payload={path:code,index_name:index,trust_name:trust,dist_name:distribution}
    archive=root/'runtime/base.zip';archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive,'x') as output:
        for name,value in payload.items():output.writestr(name,value)
    value=dict(schema_version='retained-numerical-runtime/1.0',
        archive=dict(path='runtime/base.zip',sha256=sha(archive.read_bytes()),size_bytes=archive.stat().st_size),
        index=dict(path=index_name,sha256=sha(index)),trust=dict(path=trust_name,sha256=sha(trust)),distribution=dict(path=dist_name,sha256=sha(distribution)),
        files=[dict(path=n,sha256=sha(v),size_bytes=len(v)) for n,v in payload.items()],unpacked_bytes=sum(map(len,payload.values())),
        bindings=dict(c12=c12,default=default,compact=compact))
    (root/'configs').mkdir();(root/runtime.CONFIG).write_bytes(encoded(value))
    return value,payload


def replace_archive(root,value,entries):
    archive=root/value['archive']['path'];archive.unlink()
    with zipfile.ZipFile(archive,'x') as output:
        for name,data in entries:output.writestr(name,data)
    value=deepcopy(value);value['archive'].update(sha256=sha(archive.read_bytes()),size_bytes=archive.stat().st_size)
    (root/runtime.CONFIG).write_bytes(encoded(value));return value


def test_initialize_and_repeat_verify_the_original_bytes(tmp_path):
    value,payload=fixture(tmp_path);base,proof=runtime.prepare(tmp_path)
    assert proof['full'] and proof['original_C12_sha256']==value['bindings']['c12']['sha256']
    assert {n:(base/n).read_bytes() for n in payload}==payload
    assert runtime.prepare(tmp_path)==(base,proof)
    assert runtime.numerical_binding(tmp_path)==value['bindings']['c12']
    assert runtime.workspace_artifacts(tmp_path)==base/'artifacts'


def test_archive_tamper_fails_before_initialization(tmp_path):
    value,payload=fixture(tmp_path);archive=tmp_path/value['archive']['path'];archive.write_bytes(archive.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='archive bytes'):runtime.prepare(tmp_path)
    assert not (tmp_path/runtime.CACHE).exists()


@pytest.mark.parametrize('bad_name',['../outside.py','/outside.py','C:/outside.py','src\\outside.py','src//outside.py','src/./outside.py'])
def test_invalid_inventory_names_fail_before_cache_creation(tmp_path,bad_name):
    value,_=fixture(tmp_path);value['files'][0]['path']=bad_name
    (tmp_path/runtime.CONFIG).write_bytes(encoded(value))
    with pytest.raises(ValueError,match='inventory path'):runtime.config(tmp_path)
    assert not (tmp_path/runtime.CACHE).exists()


def test_workspace_storage_is_separate_from_original_inputs(tmp_path):
    value,_=fixture(tmp_path);base,_=runtime.prepare(tmp_path)
    accepted=base/'artifacts/profile-service-v1/storage'
    assert runtime.workspace_location(tmp_path,accepted)==accepted
    for rejected in (tmp_path/'artifacts/storage',base/'artifacts',base/'src/storage',base/'artifacts/../src/storage'):
        with pytest.raises(ValueError):runtime.workspace_location(tmp_path,rejected)
    value['files'].append(dict(path='artifacts/models/model.bin',sha256='0'*64,size_bytes=0))
    (tmp_path/runtime.CONFIG).write_bytes(encoded(value))
    with pytest.raises(ValueError,match='indexed inputs'):
        runtime.workspace_location(tmp_path,base/'artifacts/models/storage')


@pytest.mark.skipif(os.name!='nt',reason='Windows native TEMP startup bound')
def test_native_temp_preflight_accepts_short_path_and_refuses_long_or_astral_paths():
    assert runtime.check_service_scratch_length(Path('D:/qa/storage'))==Path('D:/qa/storage')
    for path in (Path('D:/')/('a'*180),Path('D:/')/('\U0001f600'*90)):
        with pytest.raises(ValueError,match='too long for native Windows TEMP'):
            runtime.check_service_scratch_length(path)


def test_existing_partial_cache_is_never_overwritten(tmp_path):
    value,payload=fixture(tmp_path);target=tmp_path/runtime.cache_relative(tmp_path);target.mkdir(parents=True);foreign=target/'keep.txt';foreign.write_bytes(b'preserve')
    with pytest.raises((ValueError,FileNotFoundError)):runtime.prepare(tmp_path)
    assert foreign.read_bytes()==b'preserve' and not (target/'src/example.py').exists()


def test_changed_materialized_source_stops_reuse(tmp_path):
    value,payload=fixture(tmp_path);base,_=runtime.prepare(tmp_path);source=base/'src/example.py';source.write_bytes(b'CHANGED = 1\n')
    with pytest.raises(ValueError):runtime.prepare(tmp_path)
    assert source.read_bytes()==b'CHANGED = 1\n'


@pytest.mark.parametrize('bad_name',['../outside.py','/outside.py','C:/outside.py','src\\outside.py','src/../outside.py'])
def test_unsafe_zip_paths_are_not_written(tmp_path,bad_name):
    value,payload=fixture(tmp_path);entries=list(payload.items());entries[0]=(bad_name,entries[0][1]);replace_archive(tmp_path,value,entries)
    with pytest.raises(ValueError):runtime.prepare(tmp_path)
    assert not (tmp_path/'outside.py').exists()


def test_zip_symbolic_link_entry_is_rejected_without_OS_symlink_privilege(tmp_path):
    value,payload=fixture(tmp_path);entries=list(payload.items());info=zipfile.ZipInfo(entries[0][0]);info.create_system=3;info.external_attr=0o120777<<16
    entries[0]=(info,entries[0][1]);replace_archive(tmp_path,value,entries)
    with pytest.raises(ValueError,match='Linked or special'):runtime.prepare(tmp_path)


@pytest.mark.parametrize('duplicate',[False,True])
def test_zip_duplicates_and_case_aliases_cannot_replace_an_indexed_file(tmp_path,duplicate):
    value,payload=fixture(tmp_path);entries=list(payload.items());entries[-1]=(entries[0][0] if duplicate else entries[0][0].upper(),entries[-1][1])
    replace_archive(tmp_path,value,entries)
    with pytest.raises(ValueError):runtime.prepare(tmp_path)


def test_payload_checksum_failure_never_publishes_a_cache(tmp_path):
    value,payload=fixture(tmp_path);entries=list(payload.items());entries[0]=(entries[0][0],b'VALUE = 2\n');value=replace_archive(tmp_path,value,entries)
    with pytest.raises(ValueError,match='payload differs'):runtime.prepare(tmp_path)
    assert not (tmp_path/runtime.cache_relative(tmp_path)).exists()


def test_cancellation_retains_diagnostic_stage_without_a_complete_target(tmp_path):
    value,payload=fixture(tmp_path);calls=[0]
    def cancelled():calls[0]+=1;return calls[0]>=3
    with pytest.raises(ValueError,match='cancelled'):runtime.prepare(tmp_path,cancelled=cancelled)
    parent=tmp_path/runtime.CACHE
    assert not (tmp_path/runtime.cache_relative(tmp_path)).exists() and list(parent.glob('*.incomplete-*'))


def test_short_directory_key_never_replaces_full_archive_authentication(tmp_path):
    value,payload=fixture(tmp_path);base,_=runtime.prepare(tmp_path)
    old=value['archive']['sha256'];value['archive']['sha256']=old[:-1]+('0' if old[-1]!='0' else '1')
    (tmp_path/runtime.CONFIG).write_bytes(encoded(value))
    assert tmp_path/runtime.cache_relative(tmp_path)==base
    with pytest.raises(ValueError,match='archive bytes'):runtime.prepare(tmp_path)
    assert (base/'src/example.py').read_bytes()==payload['src/example.py']


def test_ancestral_profile_cannot_be_substituted_in_metadata(tmp_path):
    value,payload=fixture(tmp_path);value['bindings']['c12']['code']['src/example.py']='0'*64
    (tmp_path/runtime.CONFIG).write_bytes(encoded(value))
    with pytest.raises(ValueError,match='binding digest'):runtime.prepare(tmp_path)


def test_two_actual_initializers_wait_on_one_OS_lock_and_publish_one_cache(tmp_path):
    value,payload=fixture(tmp_path);control=tmp_path/'control';control.mkdir();worker=Path(__file__).with_name('retained_runtime_test_worker.py')
    children=[];logs=[]
    try:
        for i in range(2):
            log=(control/f'{i}.log').open('xb');logs.append(log)
            children.append(subprocess.Popen([sys.executable,'-B',*(['-O'] if sys.flags.optimize else []),str(worker),str(tmp_path),str(control),str(i)],stdout=log,stderr=subprocess.STDOUT))
        deadline=time.monotonic()+30
        while not (list(control.glob('waiting-*')) and list(control.glob('stage-*'))):
            if any(p.poll() is not None for p in children):raise RuntimeError('Initializer exited before real lock contention')
            if time.monotonic()>deadline:raise TimeoutError('No real initializer lock contention')
            time.sleep(.01)
        assert len(list(control.glob('stage-*')))==1
        (control/'release').write_text('go')
        for child in children:
            code=child.wait(timeout=30)
            assert code==0
    finally:
        for child in children:
            if child.poll() is None:child.kill();child.wait(timeout=10)
        for log in logs:log.close()
    results=[json.loads((control/f'result-{i}.json').read_text('utf-8')) for i in range(2)]
    assert results[0]['base']==results[1]['base'] and len(list(control.glob('stage-*')))==1
    assert all(v['optimization']==sys.flags.optimize and v['source_bytes']=='VALUE = 1\n' for v in results)
