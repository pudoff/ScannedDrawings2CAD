"""Git launcher preserves old packages while selecting the new separate release."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

PATH=Path(__file__).resolve().parents[1]/'run_unified.py'
spec=importlib.util.spec_from_file_location('git_launcher_under_test',PATH)
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)


def test_default_package_is_new_side_by_side_directory():
    assert launcher.DEFAULT_PACKAGE==launcher.ROOT/'.unified-service/v36-api-frontend-guard'


def test_old_package_recipe_mismatch_never_launches_or_overwrites(tmp_path,monkeypatch):
    root=tmp_path/'checkout';old=tmp_path/'retained-c12';(root/'configs').mkdir(parents=True)
    (root/launcher.RECIPE).write_bytes(b'new release');(old/'configs').mkdir(parents=True)
    (old/launcher.RECIPE).write_bytes(b'keep old release')
    python=old/'.venv/Scripts/python.exe';python.parent.mkdir(parents=True);python.write_bytes(b'keep interpreter')
    monkeypatch.setattr(launcher,'ROOT',root)
    monkeypatch.setattr(launcher.subprocess,'call',lambda *a,**k:pytest.fail('Old package must not launch against a new recipe'))
    with pytest.raises(SystemExit):launcher.main(['--package',str(old),'--check'])
    assert (old/launcher.RECIPE).read_bytes()==b'keep old release' and python.read_bytes()==b'keep interpreter'


def test_selected_package_invokes_its_own_interpreter_and_entrypoint(tmp_path,monkeypatch):
    root=tmp_path/'checkout';package=tmp_path/'Package With Spaces'
    for base in (root,package):
        (base/'configs').mkdir(parents=True);(base/launcher.RECIPE).write_bytes(b'same release')
    python=package/'.venv/Scripts/python.exe';python.parent.mkdir(parents=True);python.write_bytes(b'fixture')
    calls=[];monkeypatch.setattr(launcher,'ROOT',root)
    monkeypatch.setattr(launcher.subprocess,'call',lambda command,**kwargs:calls.append((command,kwargs)) or 0)
    assert launcher.main(['--package',str(package),'--check'])==0
    assert calls[0][0]==[str(python),str(package/'scripts/start_profiles_v36.py'),'--check']
    assert calls[0][1]['cwd']==package


def test_new_install_requires_both_offline_assets_before_building(tmp_path,monkeypatch):
    root=tmp_path/'checkout';root.mkdir();binary=root/'runtime.zip';binary.write_bytes(b'fixture')
    monkeypatch.setattr(launcher,'ROOT',root)
    monkeypatch.setattr(launcher.subprocess,'call',lambda *a,**k:pytest.fail('Missing capsule must fail before building'))
    with pytest.raises(SystemExit):
        launcher.main(['--install','--package',str(root/'new-package'),'--runtime-archive',str(binary)])
    assert not (root/'new-package').exists()


def test_git_install_passes_explicit_capsule_to_the_versioned_builder(tmp_path,monkeypatch):
    root=tmp_path/'checkout';root.mkdir();(root/'configs').mkdir()
    (root/launcher.RECIPE).write_bytes(b'fixture release recipe')
    binary=root/'runtime.zip';binary.write_bytes(b'binary fixture')
    capsule=root/'retained.zip';capsule.write_bytes(b'capsule fixture')
    package=root/'new-package';calls=[]
    monkeypatch.setattr(launcher,'ROOT',root)
    def run(command,**kwargs):
        calls.append(command)
        if command[4].endswith('build_unified_service_v2.py'):
            (package/'configs').mkdir(parents=True)
            (package/launcher.RECIPE).write_bytes((root/launcher.RECIPE).read_bytes())
        return 0
    monkeypatch.setattr(launcher.subprocess,'call',run)
    assert launcher.main(['--install','--package',str(package),'--runtime-archive',str(binary),
        '--retained-runtime-archive',str(capsule)])==0
    assert len(calls)==2 and calls[0][-2:]==['--retained-runtime-archive',str(capsule.resolve())]
    assert calls[1][4]==str(package/'setup_unified_runtime.py')
