"""Finite package construction from explicit source pins, without binary copying."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE = Path(__file__).resolve().parents[1]/'scripts/build_unified_runtime_v1.py'
spec = importlib.util.spec_from_file_location('unified_build_under_test', MODULE)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

PROFILE_SHA = 'a'*64


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(builder.encoded(value))


def pin(state, name):
    path = state.root/name
    return dict(path=name, sha256=builder.sha(path), size_bytes=path.stat().st_size,
                reasons=['explicit_test_dependency'])


def recipe(state, names=None):
    names = state.sources if names is None else names
    value = dict(schema_version='unified-source-selection/1.0', numerical_profile_sha256=PROFILE_SHA,
                 files=[pin(state,name) for name in names])
    write(state.root/builder.RECIPE,value)
    return value


def tree(root):
    return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.fixture
def source_package(tmp_path):
    state = SimpleNamespace(root=tmp_path/'source', core='src/cad_recovery/engine.py', tmp=tmp_path)
    path = state.root/state.core
    path.parent.mkdir(parents=True)
    path.write_bytes(b'VALUE = 1\n')
    write(state.root/builder.NUMERICAL,dict(sha256=PROFILE_SHA,schema_version='unified-cad/2.0',code={state.core:builder.sha(path)}))
    write(state.root/builder.CONTRACT,dict(schema_version='unified-release/1.0',runtime_version='fixture/1.0',
        numerical={'profile_sha256':PROFILE_SHA,'path':builder.NUMERICAL},service={'version':'V36'}))
    state.environment=dict(schema_version='unified-environment/1.0', dependencies={},font=None,
        archive=dict(filename='fixture-runtime.zip',sha256='b'*64,size_bytes=7),files=[
            dict(path='runtime/algorithm-deps/native.bin',sha256='c'*64,size_bytes=3),
            dict(path='artifacts/models/ocr.onnx',sha256='d'*64,size_bytes=4)])
    write(state.root/builder.ENVIRONMENT,state.environment)
    state.sources=[state.core,builder.NUMERICAL,builder.CONTRACT,builder.ENVIRONMENT]
    recipe(state)
    return state


@pytest.mark.parametrize('fault',[None,'omitted_code','wrong_ancestor','wrong_identity'])
def test_additional_profile_pins_code_identity_and_retained_default(source_package,fault):
    state=source_package
    primary=builder.read(state.root/builder.NUMERICAL);primary['name']='retained_default'
    write(state.root/builder.NUMERICAL,primary)
    extra=dict(name='compact',sha256='f'*64,schema_version='unified-cad/3.0',selected_default_profile_sha256=PROFILE_SHA,
        code={state.core:builder.sha(state.root/state.core)})
    if fault=='omitted_code':extra['code']['src/cad_recovery/missing.py']='0'*64
    if fault=='wrong_ancestor':extra['selected_default_profile_sha256']='0'*64
    if fault=='wrong_identity':extra['sha256']='0'*64
    name='configs/additional.json';write(state.root/name,extra);state.sources.append(name)
    contract=builder.read(state.root/builder.CONTRACT)
    contract['additional_numerical_profiles']=[dict(profile_name='compact',profile_sha256='f'*64,path=name,schema_version='unified-cad/3.0')]
    write(state.root/builder.CONTRACT,contract);recipe(state)
    output=state.tmp/'additional-profile'
    if fault:
        with pytest.raises(ValueError):builder.build(state.root,output)
        assert not output.exists()
    else:
        builder.build(state.root,output)
        from cad_recovery.unified_release_runtime_v1 import load_distribution
        distribution,index,_=load_distribution(output)
        assert distribution['numerical_profile_sha256']==PROFILE_SHA
        assert distribution['additional_numerical_profiles']==index['unified_release']['additional_numerical_profiles']=={'compact':'f'*64}


def test_two_clean_builds_have_identical_bytes_and_do_not_change_source(source_package):
    state=source_package
    before=tree(state.root)
    a,b=state.tmp/'package-A',state.tmp/'package-B'
    first=builder.build(state.root,a)
    second=builder.build(state.root,b)
    assert first==second and tree(a)==tree(b)
    assert tree(state.root)==before
    assert first['numerical_profile_sha256']==PROFILE_SHA
    assert first['environment_files']==2 and first['source_files']==5
    assert first['services_started'] is False
    assert not (a/'runtime/algorithm-deps/native.bin').exists()
    assert not (a/'artifacts/models/ocr.onnx').exists()
    assert (a/state.core).read_bytes()==before[state.core]


def test_existing_destination_is_unchanged(source_package):
    state=source_package
    output=state.tmp/'already-exists'
    output.mkdir()
    (output/'keep.txt').write_bytes(b'preserve my files')
    before=tree(output)
    with pytest.raises(ValueError,match='new destination'):
        builder.build(state.root,output)
    assert tree(output)==before


def test_equal_length_source_modification_breaks_its_pin_before_copy(source_package):
    state=source_package
    path=state.root/state.core
    path.write_bytes(b'VALUE = 2\n')
    output=state.tmp/'changed-source'
    with pytest.raises(ValueError,match='Source recipe differs'):
        builder.build(state.root,output)
    assert not output.exists()


@pytest.mark.parametrize('which',['omitted','wrong_hash','wrong_profile'])
def test_numerical_contract_cannot_be_omitted_or_relabelled(source_package,which):
    state=source_package
    if which=='omitted':
        recipe(state,[p for p in state.sources if p!=state.core])
    else:
        value=builder.read(state.root/builder.NUMERICAL)
        if which=='wrong_hash':value['code'][state.core]='e'*64
        else:value['sha256']='f'*64
        write(state.root/builder.NUMERICAL,value)
        recipe(state)
    output=state.tmp/'bad-numerical'
    with pytest.raises(ValueError):
        builder.build(state.root,output)
    assert not output.exists()


@pytest.mark.parametrize('use_alias',[False,True])
def test_environment_cannot_replace_a_selected_source_file(source_package,use_alias):
    state=source_package
    state.environment['files'].append(dict(path=state.core.upper() if use_alias else state.core,
        sha256=builder.sha(state.root/state.core),size_bytes=(state.root/state.core).stat().st_size))
    write(state.root/builder.ENVIRONMENT,state.environment)
    recipe(state)
    output=state.tmp/'environment-collision'
    with pytest.raises(ValueError):
        builder.build(state.root,output)
    assert not output.exists()


def test_environment_aliases_are_rejected_case_insensitively(source_package):
    state=source_package
    duplicate=deepcopy(state.environment['files'][0])
    duplicate['path']=duplicate['path'].upper()
    state.environment['files'].append(duplicate)
    write(state.root/builder.ENVIRONMENT,state.environment)
    recipe(state)
    output=state.tmp/'environment-alias'
    with pytest.raises(ValueError):
        builder.build(state.root,output)
    assert not output.exists()


@pytest.mark.parametrize('bad_path',['../escape.py','/escape.py','C:/escape.py','src/../escape.py','src\\escape.py'])
@pytest.mark.parametrize('where',['source','environment'])
def test_recipe_and_environment_paths_cannot_escape_source_root(source_package,bad_path,where):
    state=source_package
    invalid=dict(path=bad_path,sha256='0'*64,size_bytes=0,reasons=['hostile_path'])
    if where=='source':
        value=recipe(state)
        value['files'].append(invalid)
        write(state.root/builder.RECIPE,value)
    else:
        state.environment['files'].append(invalid)
        write(state.root/builder.ENVIRONMENT,state.environment)
        recipe(state)
    output=state.tmp/'path-escape'
    with pytest.raises(ValueError):
        builder.build(state.root,output)
    assert not output.exists()


def test_selected_source_requires_a_reason_and_has_one_case_owner(source_package):
    state=source_package
    value=recipe(state)
    value['files'][0]['reasons']=[]
    write(state.root/builder.RECIPE,value)
    with pytest.raises(ValueError,match='Source recipe differs'):
        builder.build(state.root,state.tmp/'no-reason')
    value=recipe(state)
    alias=deepcopy(value['files'][0])
    alias['path']=alias['path'].upper()
    value['files'].append(alias)
    write(state.root/builder.RECIPE,value)
    with pytest.raises(ValueError,match='Source recipe differs'):
        builder.build(state.root,state.tmp/'aliased-source')


def test_source_changed_during_copy_never_publishes_distribution(source_package,monkeypatch):
    state=source_package
    original=builder.shutil.copyfile
    def copy(source,target):
        if source==state.root/state.core:
            source.write_bytes(b'VALUE = 3\n')
        return original(source,target)
    monkeypatch.setattr(builder.shutil,'copyfile',copy)
    output=state.tmp/'mid-build-change'
    with pytest.raises(ValueError,match='Source changed while packaging'):
        builder.build(state.root,output)
    assert not (output/'unified-runtime-distribution.json').exists()


def test_required_numerical_code_cannot_be_deferred_to_binary_archive(source_package):
    state=source_package
    state.environment['files'].append(dict(path=state.core,sha256=builder.sha(state.root/state.core),
        size_bytes=(state.root/state.core).stat().st_size))
    write(state.root/builder.ENVIRONMENT,state.environment)
    recipe(state,[p for p in state.sources if p!=state.core])
    output=state.tmp/'missing-numerical-source'
    with pytest.raises(ValueError):
        builder.build(state.root,output)
    assert not output.exists()


@pytest.mark.parametrize('path',[builder.INDEX,builder.TRUST,builder.RECIPE,'unified-runtime-distribution.json'])
def test_binary_archive_cannot_own_generated_or_source_metadata(source_package,path):
    state=source_package
    state.environment['files'].append(dict(path=path,sha256='0'*64,size_bytes=1))
    write(state.root/builder.ENVIRONMENT,state.environment)
    recipe(state)
    output=state.tmp/'reserved-environment'
    with pytest.raises(ValueError):
        builder.build(state.root,output)
    assert not output.exists()


@pytest.mark.parametrize('folder',['src','scripts','configs','runtime','artifacts/models',
                                 'artifacts/service-runtime-v1/deps','artifacts/service-postgres-v1/pgsql'])
def test_destination_cannot_pollute_managed_source_directories(source_package,folder):
    state=source_package
    before=tree(state.root)
    with pytest.raises(ValueError):
        builder.build(state.root,state.root/folder/'new-package')
    assert tree(state.root)==before
