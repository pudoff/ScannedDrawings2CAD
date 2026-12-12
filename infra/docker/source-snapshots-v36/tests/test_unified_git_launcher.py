"""Git launcher preserves old packages while selecting the new separate release."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

PATH=Path(__file__).resolve().parents[1]/'run_unified.py'
spec=importlib.util.spec_from_file_location('git_launcher_under_test',PATH)
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)


def test_default_package_is_new_side_by_side_directory():
    assert launcher.DEFAULT_PACKAGE==launcher.ROOT/'.unified-service/v36-compact'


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
