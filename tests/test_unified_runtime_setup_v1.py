"""Offline installer boundaries: exact payload, no replacement, isolated bootstrap."""
import hashlib
import errno
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

SPEC = importlib.util.spec_from_file_location('setup_unified_runtime_tests',
                                            Path(__file__).resolve().parents[1]/'setup_unified_runtime.py')
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def package(tmp_path, contents=None, *, entries=None):
    contents = contents or {'artifacts/models/test/model.onnx':b'fixed-model',
                            'runtime/algorithm-deps/component.py':b'fixed-code'}
    archive = tmp_path/'runtime.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, value in (entries if entries is not None else contents.items()):
            bundle.writestr(name, value)
    rows = [dict(path=name, size_bytes=len(data), sha256=sha(data)) for name,data in contents.items()]
    specification = dict(filename=archive.name, size_bytes=archive.stat().st_size, sha256=setup.digest(archive))
    root = tmp_path/'Release With Spaces'
    root.mkdir()
    return root, archive, specification, rows, contents


def assert_no_payload(root, rows):
    assert all(not (root/row['path']).exists() for row in rows)
    assert not list(root.glob('.unified-setup-*'))


def test_install_exact_payload_and_keep_matching_file_unchanged(tmp_path):
    root, archive, spec, rows, contents = package(tmp_path)
    old = root/rows[0]['path']
    old.parent.mkdir(parents=True)
    old.write_bytes(contents[rows[0]['path']])
    stamp = old.stat().st_mtime_ns
    assert setup.install_archive(root, archive, spec, rows) == 1
    assert old.stat().st_mtime_ns == stamp
    assert all((root/name).read_bytes() == value for name,value in contents.items())
    assert setup.install_archive(root, archive, spec, rows) == 0
    assert not list(root.glob('.unified-setup-*'))


def test_case_alias_is_explicitly_mapped_to_index_spelling(tmp_path):
    contents = {'artifacts/models/test/PP_OCR.onnx':b'model'}
    root, archive, spec, rows, _ = package(tmp_path, contents,
        entries=[('artifacts/models/test/pp_ocr.onnx', b'model')])
    assert setup.install_archive(root, archive, spec, rows) == 1
    assert (root/rows[0]['path']).read_bytes() == b'model'


def test_verified_publication_uses_private_atomic_links_then_removes_temporary_names(tmp_path, monkeypatch):
    root, archive, specification, rows, contents = package(tmp_path)
    original = setup.os.link
    links = []
    def link(source, destination, **kwargs):
        assert source.resolve().is_relative_to(root.resolve())
        assert destination.resolve().is_relative_to(root.resolve())
        assert source.relative_to(root).parts[0].startswith('.unified-setup-')
        assert kwargs == {'follow_symlinks':False}
        original(source, destination, **kwargs)
        assert source.stat().st_ino == destination.stat().st_ino
        links.append((source, destination))
    monkeypatch.setattr(setup.os,'link',link)
    monkeypatch.setattr(setup.os,'fsync',lambda fd:pytest.fail('Fast publication copied/fsynced the payload again'))
    assert setup.install_archive(root,archive,specification,rows) == len(rows)
    assert len(links) == len(rows)
    assert all(not source.exists() and destination.stat().st_nlink == 1 for source,destination in links)
    assert all((root/name).read_bytes() == data for name,data in contents.items())


@pytest.mark.parametrize('identical', [False, True])
def test_atomic_link_race_preserves_a_newly_existing_destination(tmp_path, monkeypatch, identical):
    root, archive, specification, rows, _ = package(tmp_path, {'artifacts/models/a.onnx':b'model'})
    replacement = b'model' if identical else b'other-writer'
    def racing_link(source, destination, **kwargs):
        destination.write_bytes(replacement)
        raise FileExistsError(destination)
    monkeypatch.setattr(setup.os,'link',racing_link)
    if identical:
        assert setup.install_archive(root,archive,specification,rows) == 0
    else:
        with pytest.raises(ValueError,match='destination changed'):
            setup.install_archive(root,archive,specification,rows)
    assert (root/rows[0]['path']).read_bytes() == replacement
    assert not list(root.glob('.unified-setup-*'))


@pytest.mark.parametrize('error_code', [errno.EPERM, errno.EXDEV, errno.ENOSYS])
def test_unsupported_links_fall_back_to_exclusive_copy_with_fsync(tmp_path, monkeypatch, error_code):
    root, archive, specification, rows, contents = package(tmp_path)
    def unsupported(*args, **kwargs):
        raise OSError(error_code,'Hard links unavailable')
    monkeypatch.setattr(setup.os,'link',unsupported)
    syncs = []
    original = setup.os.fsync
    def sync(fd):
        syncs.append(fd)
        original(fd)
    monkeypatch.setattr(setup.os,'fsync',sync)
    assert setup.install_archive(root,archive,specification,rows) == len(rows)
    assert len(syncs) == len(rows)
    assert all((root/name).read_bytes() == data for name,data in contents.items())
    assert all((root/row['path']).stat().st_nlink == 1 for row in rows)


def test_unexpected_link_error_is_not_hidden_by_fallback(tmp_path, monkeypatch):
    root, archive, specification, rows, _ = package(tmp_path)
    def unavailable(*args, **kwargs):
        raise FileNotFoundError(errno.ENOENT,'Private source disappeared')
    monkeypatch.setattr(setup.os,'link',unavailable)
    monkeypatch.setattr(setup.os,'fsync',lambda fd:pytest.fail('Unexpected fallback'))
    with pytest.raises(FileNotFoundError,match='Private source disappeared'):
        setup.install_archive(root,archive,specification,rows)
    assert_no_payload(root,rows)


def test_post_link_hash_failure_removes_only_the_owned_publication(tmp_path, monkeypatch):
    root, archive, specification, rows, _ = package(tmp_path, {'artifacts/models/a.onnx':b'model'})
    original = setup.os.link
    def corrupt(source,destination,**kwargs):
        original(source,destination,**kwargs)
        destination.write_bytes(b'changed-after-staging')
    monkeypatch.setattr(setup.os,'link',corrupt)
    with pytest.raises(ValueError,match='Published runtime file differs'):
        setup.install_archive(root,archive,specification,rows)
    assert_no_payload(root,rows)


def test_post_link_inode_change_does_not_remove_an_intervening_replacement(tmp_path, monkeypatch):
    root, archive, specification, rows, _ = package(tmp_path, {'artifacts/models/a.onnx':b'model'})
    original = setup.os.link
    def replace(source,destination,**kwargs):
        original(source,destination,**kwargs)
        destination.unlink()
        destination.write_bytes(b'intervening-writer')
    monkeypatch.setattr(setup.os,'link',replace)
    with pytest.raises(ValueError,match='Published runtime file differs'):
        setup.install_archive(root,archive,specification,rows)
    assert (root/rows[0]['path']).read_bytes() == b'intervening-writer'
    assert not list(root.glob('.unified-setup-*'))


@pytest.mark.parametrize('bad_entry', ['../escape.py','runtime/algorithm-deps/../escape.py',
                                     'C:/escape.py','runtime\\algorithm-deps\\escape.py'])
def test_zip_traversal_is_rejected_without_publication(tmp_path, bad_entry):
    root, archive, spec, rows, _ = package(tmp_path, entries=[(bad_entry,b'bad')])
    with pytest.raises(ValueError,match='file list'):
        setup.install_archive(root, archive, spec, rows)
    assert_no_payload(root, rows)
    assert not (tmp_path/'escape.py').exists()


def test_case_colliding_archive_members_are_rejected(tmp_path):
    root, archive, spec, rows, _ = package(tmp_path, {'artifacts/models/a.onnx':b'a'},
        entries=[('artifacts/models/a.onnx',b'a'),('artifacts/models/A.onnx',b'a')])
    with pytest.raises(ValueError,match='file list'):
        setup.install_archive(root, archive, spec, rows)
    assert_no_payload(root, rows)


def test_symbolic_link_member_is_rejected(tmp_path):
    entry = zipfile.ZipInfo('artifacts/models/a.onnx')
    entry.create_system = 3
    entry.external_attr = (0o120777 << 16)
    root, archive, spec, rows, _ = package(tmp_path, {'artifacts/models/a.onnx':b'target'},
                                         entries=[(entry,b'target')])
    with pytest.raises(ValueError,match='Invalid archive member'):
        setup.install_archive(root, archive, spec, rows)
    assert_no_payload(root, rows)


@pytest.mark.parametrize('field,value', [('sha256','0'*64), ('size_bytes',1)])
def test_archive_identity_is_checked_before_extract(tmp_path, field, value):
    root, archive, spec, rows, _ = package(tmp_path)
    spec[field] = value
    with pytest.raises(ValueError,match='archive'):
        setup.install_archive(root, archive, spec, rows)
    assert_no_payload(root, rows)


def test_late_member_corruption_never_publishes_an_earlier_member(tmp_path):
    root, archive, spec, rows, _ = package(tmp_path)
    rows[-1]['sha256'] = '0'*64
    with pytest.raises(ValueError,match='Extracted runtime file differs'):
        setup.install_archive(root, archive, spec, rows)
    assert_no_payload(root, rows)


def test_member_size_differs_even_if_archive_hash_matches(tmp_path):
    root, archive, spec, rows, _ = package(tmp_path)
    rows[-1]['size_bytes'] += 1
    with pytest.raises(ValueError,match='Invalid archive member'):
        setup.install_archive(root, archive, spec, rows)
    assert_no_payload(root, rows)


def test_mismatching_existing_file_is_never_replaced(tmp_path):
    root, archive, spec, rows, _ = package(tmp_path)
    old = root/rows[0]['path']
    old.parent.mkdir(parents=True)
    old.write_bytes(b'local-change')
    with pytest.raises(ValueError,match='Existing runtime file differs'):
        setup.install_archive(root, archive, spec, rows)
    assert old.read_bytes() == b'local-change'
    assert not (root/rows[-1]['path']).exists()


def test_duplicate_payload_destinations_are_rejected(tmp_path):
    root, archive, spec, rows, _ = package(tmp_path)
    rows.append(dict(rows[0],path=rows[0]['path'].upper()))
    with pytest.raises(ValueError,match='duplicate'):
        setup.install_archive(root, archive, spec, rows)
    assert_no_payload(root, rows)


def test_linked_destination_is_rejected(tmp_path, monkeypatch):
    root, archive, spec, rows, _ = package(tmp_path)
    original = Path.is_symlink
    monkeypatch.setattr(Path,'is_symlink',lambda self:self == root/'artifacts' or original(self))
    with pytest.raises(ValueError,match='Linked runtime path'):
        setup.install_archive(root, archive, spec, rows)
    assert_no_payload(root, rows)


@pytest.mark.parametrize('name', ['artifacts/models/A.onnx.', 'artifacts/models/A.onnx ',
                                 'artifacts/models/NUL.onnx', 'artifacts/models/x?.onnx'])
def test_windows_alias_and_device_paths_are_rejected(tmp_path, name):
    with pytest.raises(ValueError,match='Windows runtime path'):
        setup.inside(tmp_path,name)


def test_source_check_precedes_environment_install_and_venv(tmp_path, monkeypatch):
    root, archive, spec, rows, _ = package(tmp_path)
    monkeypatch.setattr(setup,'require_python',lambda:None)
    def reject(*args):
        raise ValueError('source changed')
    api = SimpleNamespace(load_distribution=lambda root:({'archive':spec},{},{}),verify_source=reject)
    with pytest.raises(ValueError,match='source changed'):
        setup.install(root,archive,api=api)
    assert_no_payload(root, rows)
    assert not (root/'.venv').exists()


def test_offline_install_is_idempotent_and_bootstraps_only_local_checker(tmp_path, monkeypatch):
    root, archive, spec, rows, _ = package(tmp_path)
    monkeypatch.setattr(setup,'require_python',lambda:None)
    calls = []
    api = SimpleNamespace(load_distribution=lambda root:({'archive':spec},{},{}),
                          verify_source=lambda root,index:calls.append('source'),
                          expected_environment=lambda index:rows)
    python = root/'.venv/Scripts/python.exe'
    monkeypatch.setattr(setup,'ensure_venv',lambda root:(python,False))
    monkeypatch.setenv('PYTHONPATH','foreign-checkout')
    monkeypatch.setenv('PYTHONHOME','foreign-python')
    def child(argv, **kwargs):
        assert argv == [str(python),'-I','-S','-B',str(root/'scripts/check_unified_runtime_v1.py'),'--check']
        assert kwargs['cwd'] == root and kwargs['check']
        assert not {'PYTHONPATH','PYTHONHOME'} & kwargs['env'].keys()
        calls.append('isolated-check')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(setup.subprocess,'run',child)
    result = setup.install(root, archive, api=api)
    assert result == dict(installed_environment_files=2,venv_created=False,services_started=False)
    # All exact files are present, so an absent archive is no longer needed.
    assert setup.install(root, root/'absent.zip', api=api)['installed_environment_files'] == 0
    assert calls == ['source','isolated-check','source','isolated-check']


def test_installer_arguments_are_accepted_by_the_real_checker_parser(tmp_path, monkeypatch):
    root, archive, specification, rows, _ = package(tmp_path)
    script = Path(__file__).resolve().parents[1]/'scripts/check_unified_runtime_v1.py'
    spec = importlib.util.spec_from_file_location('unified_checker_cli_setup_test',script)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    calls = []
    monkeypatch.setattr(checker,'ROOT',root)
    monkeypatch.setattr(checker,'check',lambda selected:calls.append(selected) or {'ok':True})
    monkeypatch.setattr(checker,'run_numerical',lambda *args:pytest.fail('Installer started conversion'))
    monkeypatch.setattr(setup,'require_python',lambda:None)
    monkeypatch.setattr(setup,'ensure_venv',lambda selected:(selected/'.venv/Scripts/python.exe',False))
    api = SimpleNamespace(load_distribution=lambda selected:({'archive':specification},{},{}),
                          verify_source=lambda *args:None,expected_environment=lambda index:rows)
    def invoke_real_parser(argv, **kwargs):
        # Exercise the actual CLI contract. Without --check this raises argparse
        # SystemExit rather than merely satisfying a mocked subprocess call.
        monkeypatch.setattr(checker.sys,'argv',argv[4:])
        checker.main()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(setup.subprocess,'run',invoke_real_parser)
    setup.install(root,archive,api=api)
    assert calls == [root]


def test_missing_archive_is_actionable_without_network_or_venv(tmp_path, monkeypatch):
    root, archive, spec, rows, _ = package(tmp_path)
    monkeypatch.setattr(setup,'require_python',lambda:None)
    api = SimpleNamespace(load_distribution=lambda root:({'archive':spec},{},{}),
                          verify_source=lambda *args:None,expected_environment=lambda index:rows)
    with pytest.raises(FileNotFoundError,match='No network download'):
        setup.install(root,api=api)
    assert not (root/'.venv').exists()
    assert_no_payload(root,rows)


def test_fresh_venv_is_created_without_pip_and_identity_is_checked(tmp_path, monkeypatch):
    root = tmp_path/'clean'
    root.mkdir()
    options = []
    class Builder:
        def __init__(self, **kwargs):
            options.append(kwargs)
        def create(self, folder):
            (folder/'Scripts').mkdir(parents=True)
            (folder/'Scripts/python.exe').write_bytes(b'venv-launcher')
    monkeypatch.setattr(setup.venv,'EnvBuilder',Builder)
    def child(argv,**kwargs):
        assert argv[1:5] == ['-I','-S','-B','-c']
        return SimpleNamespace(stdout=json.dumps(dict(version='3.14.6',implementation='CPython',machine='AMD64',
                platform='win32',prefix=str(root/'.venv'),executable=str(root/'.venv/Scripts/python.exe'))))
    monkeypatch.setattr(setup.subprocess,'run',child)
    python, created = setup.ensure_venv(root)
    assert created and python == root/'.venv/Scripts/python.exe'
    assert options == [dict(with_pip=False,clear=False,symlinks=False)]
    assert not setup.ensure_venv(root)[1]
    assert len(options) == 1


def test_existing_incomplete_venv_is_not_overwritten(tmp_path):
    root = tmp_path/'clean'
    (root/'.venv').mkdir(parents=True)
    marker = root/'.venv/keep.txt'
    marker.write_text('keep')
    with pytest.raises(ValueError,match='incomplete'):
        setup.ensure_venv(root)
    assert marker.read_text() == 'keep'


def test_existing_venv_with_wrong_patch_version_is_refused(tmp_path, monkeypatch):
    root = tmp_path/'clean'
    python = root/'.venv/Scripts/python.exe'
    python.parent.mkdir(parents=True)
    python.write_bytes(b'keep')
    identity = dict(version='3.14.5',implementation='CPython',machine='AMD64',platform='win32',
                    prefix=str(root/'.venv'),executable=str(python))
    monkeypatch.setattr(setup.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(stdout=json.dumps(identity)))
    with pytest.raises(ValueError,match='3.14.6'):
        setup.ensure_venv(root)
    assert python.read_bytes() == b'keep'


def test_exact_python_patch_is_required(monkeypatch):
    monkeypatch.setattr(setup.platform,'python_version',lambda:'3.14.5')
    with pytest.raises(RuntimeError,match='3.14.6'):
        setup.require_python()


def test_imported_verifier_must_come_from_same_release(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.importlib,'import_module',lambda name:SimpleNamespace(__file__=str(tmp_path/'other.py')))
    with pytest.raises(RuntimeError,match='another checkout'):
        setup.load_api(tmp_path/'release')
