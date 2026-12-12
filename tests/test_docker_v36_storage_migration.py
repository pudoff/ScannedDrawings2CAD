"""Protect user history and rollback files when switching the default Docker."""
import importlib.util
import json
from pathlib import Path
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
