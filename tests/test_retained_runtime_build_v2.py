"""An offline capsule is a checked release asset, never a Git source mutation."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
from test_unified_runtime_build_v1 import source_package,PROFILE_SHA
import test_unified_runtime_build_v1 as old

PATH=Path(__file__).resolve().parents[1]/'scripts/build_unified_runtime_v2.py'
spec=importlib.util.spec_from_file_location('retained_runtime_builder_under_test',PATH)
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)


@pytest.fixture
def selection(source_package):
    state=source_package
    numerical=old.builder.read(state.root/old.builder.NUMERICAL)
    numerical['schema_version']='unified-cad/4.0'
    old.write(state.root/builder.NUMERICAL,numerical)
    contract=old.builder.read(state.root/old.builder.CONTRACT)
    contract['numerical']['path']=builder.NUMERICAL
    contract['service']['integration_state']='stage4_retained_C12_API_IO_guard'
    old.write(state.root/builder.CONTRACT,contract)
    names=state.sources+[builder.NUMERICAL,builder.CONTRACT]
    capsule=state.tmp/'offline-retained.zip';capsule.write_bytes(b'checked offline asset fixture')
    asset=dict(path='runtime/retained-c12-runtime-v1.zip',sha256=builder.sha(capsule),size_bytes=capsule.stat().st_size,reasons=['retained_numerical_asset'])
    recipe=dict(schema_version='unified-source-selection/1.0',numerical_profile_sha256=PROFILE_SHA,
        files=[old.pin(state,name) for name in names]+[asset])
    old.write(state.root/builder.RECIPE,recipe)
    return SimpleNamespace(state=state,capsule=capsule,recipe=recipe)


def test_external_retained_capsule_is_verified_and_copied_without_touching_checkout(selection):
    s=selection;state=s.state;before=old.tree(state.root);original=s.capsule.read_bytes()
    output=state.tmp/'new-release'
    builder.build(state.root,output,retained_archive=s.capsule)
    assert (output/'runtime/retained-c12-runtime-v1.zip').read_bytes()==original
    assert old.tree(state.root)==before and s.capsule.read_bytes()==original
    assert not (state.root/'runtime/retained-c12-runtime-v1.zip').exists()


@pytest.mark.parametrize('fault',['missing','changed','wrong_same_size'])
def test_missing_or_changed_capsule_prevents_any_package_creation(selection,fault):
    s=selection;state=s.state;output=state.tmp/'not-created'
    if fault=='missing':s.capsule.unlink()
    elif fault=='changed':s.capsule.write_bytes(b'wrong asset')
    else:s.capsule.write_bytes(b'X'+s.capsule.read_bytes()[1:])
    with pytest.raises((ValueError,FileNotFoundError)):
        builder.build(state.root,output,retained_archive=s.capsule)
    assert not output.exists()
