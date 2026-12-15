"""Protect user history and rollback files when switching the default Docker."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest

spec = importlib.util.spec_from_file_location('migration',
    Path(__file__).resolve().parents[1]/'infra/scripts/container/v36_storage_migration.py')
migration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migration)


@pytest.fixture
def history(tmp_path):
    source = tmp_path/'old'
    source.mkdir()
    identifier = str(uuid4())
    (source/'storage-id.json').write_text(json.dumps({'storage_id': identifier}))
    result = source/'attempts'/'run'/'result.dxf'
    result.parent.mkdir(parents=True)
    result.write_bytes(bytes([48, 13, 10, 255, 0, 13, 10]))
    return source, tmp_path/'new', identifier


def test_history_is_exact_and_later_edits_survive_repeated_setup(history):
    source, target, identifier = history
    before = migration.inventory(source)
    assert migration.copy_storage(source, target, identifier)['state'] == 'copied'
    assert migration.inventory(target) == before == migration.inventory(source)
    (target/'new-edit.dxf').write_bytes(b'new user revision')
    assert migration.copy_storage(source, target, identifier)['state'] == 'already_migrated'
    assert (target/'new-edit.dxf').read_bytes() == b'new user revision'
    assert migration.inventory(source) == before


def test_mismatched_database_cannot_adopt_legacy_files(history):
    source, target, _ = history
    with pytest.raises(ValueError, match='does not match'):
        migration.copy_storage(source, target, uuid4())
    assert not target.exists()


def test_foreign_target_is_never_overwritten(history):
    source, target, identifier = history
    target.mkdir()
    original = json.dumps({'storage_id': str(uuid4())}).encode()
    (target/'storage-id.json').write_bytes(original)
    with pytest.raises(ValueError, match='another database'):
        migration.copy_storage(source, target, identifier)
    assert (target/'storage-id.json').read_bytes() == original


def test_interrupted_copy_is_not_published(history, monkeypatch):
    source, target, identifier = history
    def interrupted(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(migration.shutil, 'copytree', interrupted)
    before = migration.inventory(source)
    with pytest.raises(OSError, match='disk full'):
        migration.copy_storage(source, target, identifier)
    assert not target.exists()
    assert migration.inventory(source) == before


def test_source_changed_during_copy_is_not_published(history, monkeypatch):
    source, target, identifier = history
    original = migration.shutil.copytree
    def changing(*args, **kwargs):
        value = original(*args, **kwargs)
        (source/'new-file').write_bytes(b'late upload')
        return value
    monkeypatch.setattr(migration.shutil, 'copytree', changing)
    with pytest.raises(ValueError, match='changed during migration'):
        migration.copy_storage(source, target, identifier)
    assert not target.exists()


def test_nested_destination_cannot_recursively_copy_itself(history):
    source, _, identifier = history
    with pytest.raises(ValueError, match='overlap'):
        migration.copy_storage(source, source/'nested', identifier)


@pytest.fixture
def upgrade(history, tmp_path, monkeypatch):
    source, _, identifier = history
    volume = tmp_path/'c12'
    old = volume/'0e1f1af458376f43/artifacts/service/storage'
    target = volume/'1111222233334444/artifacts/service/storage'
    target.parent.mkdir(parents=True)
    shutil.copytree(source, old)
    settings = SimpleNamespace(root=target, dsn='test')
    state = SimpleNamespace(active=0, connections=0)

    class Database:
        def __enter__(self):
            state.connections += 1
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query):
            if query.startswith('SET '):
                return
            if 'to_regclass' in query:
                row = ('cad_service_v1.storage_binding',)
            elif 'SELECT storage_id' in query:
                row = (identifier,)
            elif 'count(*)' in query:
                row = (state.active,)
            else:
                raise AssertionError(query)
            return SimpleNamespace(fetchone=lambda: row)

    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(LOCK_EX=2, flock=lambda fd, mode: None))
    monkeypatch.setitem(sys.modules, 'psycopg', SimpleNamespace(connect=lambda *a, **k: Database()))
    return volume/'storage', old, settings, state


def test_new_archive_recovers_unique_matching_history_and_preserves_edits(upgrade):
    legacy, old, settings, state = upgrade
    foreign = legacy.parent/'00aabbccddeeff11/artifacts/service/storage'
    foreign.mkdir(parents=True)
    (foreign/'storage-id.json').write_text(json.dumps({'storage_id': str(uuid4())}))
    shutil.copytree(old, legacy.parent/'incomplete/artifacts/service/storage')
    before = migration.inventory(old)
    migration.migrate_database_storage(legacy, settings)
    assert migration.inventory(settings.root) == before == migration.inventory(old)
    (settings.root/'edit.dxf').write_bytes(b'current')
    migration.migrate_database_storage(legacy, settings)
    assert state.connections == 1
    assert (settings.root/'edit.dxf').read_bytes() == b'current'
    assert migration.inventory(old) == before


def test_fresh_volume_and_legacy_flat_layout(upgrade):
    legacy, old, settings, state = upgrade
    backup = legacy.parent/'backup'
    old.rename(backup)
    migration.migrate_database_storage(legacy, settings)
    assert not settings.root.exists() and state.connections == 0
    backup.rename(legacy)
    migration.migrate_database_storage(legacy, settings)
    assert migration.inventory(settings.root) == migration.inventory(legacy)


@pytest.mark.parametrize('previous', ['storage', '1234567890abcdef/artifacts/service/storage'])
def test_matching_stores_are_ambiguous(upgrade, previous):
    legacy, old, settings, _ = upgrade
    shutil.copytree(old, legacy.parent/previous)
    with pytest.raises(ValueError, match='Multiple previous'):
        migration.migrate_database_storage(legacy, settings)
    assert not settings.root.exists()


def test_repeated_archive_changes_copy_latest_edits_by_receipt_chain(upgrade):
    legacy, old, settings, _ = upgrade
    latest = old
    for archive in ('1c39688781514b89', '0000000000000001'):
        settings.root = legacy.parent/archive/'artifacts/service/storage'
        migration.migrate_database_storage(legacy, settings)
        assert migration.inventory(settings.root) == migration.inventory(latest)
        (settings.root/'edit.dxf').write_bytes(archive.encode())
        latest = settings.root
    settings.root = legacy.parent/'ff005500ff005500/artifacts/service/storage'
    migration.migrate_database_storage(legacy, settings)
    assert migration.inventory(settings.root) == migration.inventory(latest)
    assert not (old/'edit.dxf').exists()


@pytest.mark.parametrize('field', ['source', 'target', 'state', 'storage_id', 'inventory_sha256'])
def test_untrusted_receipt_cannot_pick_a_previous_archive(upgrade, field):
    legacy, old, settings, _ = upgrade
    other = legacy.parent/'1c39688781514b89/artifacts/service/storage'
    receipt = migration.copy_storage(old, other, migration.identity(old))
    receipt[field] = 'invalid'
    other.with_name('legacy-storage-migration-v1.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='Invalid storage migration receipt'):
        migration.migrate_database_storage(legacy, settings)
    assert not settings.root.exists()


def test_rollback_edits_cannot_be_ignored(upgrade):
    legacy, old, settings, _ = upgrade
    other = legacy.parent/'1c39688781514b89/artifacts/service/storage'
    migration.copy_storage(old, other, migration.identity(old))
    (old/'late-edit.dxf').write_bytes(b'created after rollback')
    with pytest.raises(ValueError, match='changed source'):
        migration.migrate_database_storage(legacy, settings)
    assert not settings.root.exists()


def test_two_verified_copies_of_same_source_remain_ambiguous(upgrade):
    legacy, old, settings, _ = upgrade
    for archive in ('1c39688781514b89', '0000000000000001'):
        other = legacy.parent/archive/'artifacts/service/storage'
        migration.copy_storage(old, other, migration.identity(old))
    with pytest.raises(ValueError, match='Multiple previous'):
        migration.migrate_database_storage(legacy, settings)
    assert not settings.root.exists()


def test_cyclic_receipts_cannot_select_an_unrelated_store(upgrade):
    legacy, old, settings, _ = upgrade
    shutil.copytree(old, legacy)
    other = legacy.parent/'1c39688781514b89/artifacts/service/storage'
    identifier = migration.identity(old)
    migration.copy_storage(old, other, identifier)
    reverse = migration.copy_receipt(other, old, identifier, migration.inventory(other))
    old.with_name('legacy-storage-migration-v1.json').write_text(json.dumps(reverse))
    with pytest.raises(ValueError, match='Multiple previous'):
        migration.migrate_database_storage(legacy, settings)
    assert not settings.root.exists()


def test_active_jobs_block_copy_from_previous_archive(upgrade):
    legacy, old, settings, state = upgrade
    state.active = 1
    with pytest.raises(ValueError, match='queued/running'):
        migration.migrate_database_storage(legacy, settings)
    assert not settings.root.exists() and old.exists()


def test_init_configures_storage_after_successful_check(monkeypatch):
    path = Path(migration.__file__).with_name('v36_entrypoint.py')
    spec = importlib.util.spec_from_file_location('entrypoint', path)
    entrypoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entrypoint)
    calls = []
    def run_path(script):
        if script == entrypoint.SERVICE:
            return {'configure_storage': lambda: calls.append('configure')}
        return {'migrate_database_storage': lambda legacy, settings: calls.append('migrate')}
    monkeypatch.setattr(sys, 'argv', [str(path), 'init'])
    monkeypatch.setattr(entrypoint.runpy, 'run_path', run_path)
    monkeypatch.setattr(entrypoint.subprocess, 'run', lambda args, **kw: calls.append(args[-1]))
    monkeypatch.setattr(entrypoint.os, 'execv', lambda exe, args: calls.append(args[-1]))
    monkeypatch.setitem(sys.modules, 'cad_recovery.unified_service_entry_v1',
                        SimpleNamespace(settings_from_environment=lambda: calls.append('settings')))
    entrypoint.main()
    assert calls == ['check', 'configure', 'settings', 'migrate', 'init']
