"""Copy quiescent legacy or previous V36 storage, preserving every byte and its UUID.

Legacy files are never changed. Existing V36 storage is never recopied.
Run only during setup, after stopping the legacy application containers.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
from uuid import UUID, uuid4


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_root(path):
    path = Path(path).absolute()
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink() or getattr(ancestor, 'is_junction', lambda: False)():
            raise ValueError('Linked storage is unsupported')
    return path


def identity(root):
    path = root/'storage-id.json'
    if path.is_symlink():
        raise ValueError('Linked storage identity')
    return str(UUID(json.loads(path.read_text('utf8'))['storage_id']))


def inventory(root):
    result = {}
    for path in sorted(root.rglob('*')):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError('Linked or special storage entry: ' + str(path))
        result[path.relative_to(root).as_posix()] = (path.stat().st_size, digest(path))
    return result


def copy_receipt(source, target, expected_id, before):
    return dict(state='copied', storage_id=expected_id, files=len(before),
        size_bytes=sum(row[0] for row in before.values()), source=str(source), target=str(target),
        inventory_sha256=hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest())


def copy_storage(source, target, expected_id):
    source, target = checked_root(source), checked_root(target)
    expected_id = str(UUID(str(expected_id)))
    if source == target or target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError('Migration source and target overlap')
    if identity(source) != expected_id:
        raise ValueError('Legacy storage does not match the database')
    if target.exists():
        if identity(target) != expected_id:
            raise ValueError('Existing V36 storage belongs to another database')
        return dict(state='already_migrated', storage_id=expected_id)
    before = inventory(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.with_name(target.name + '.migration-' + uuid4().hex)
    # Keep incomplete copies for diagnosis. Never merge or overwrite.
    shutil.copytree(source, stage, symlinks=True)
    if inventory(stage) != before or inventory(source) != before:
        raise ValueError('Storage changed during migration; copy was not published')
    if target.exists():
        raise FileExistsError('Migration target appeared during copy')
    stage.rename(target)
    receipt = copy_receipt(source, target, expected_id, before)
    with target.with_name('legacy-storage-migration-v1.json').open('x', encoding='utf8') as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.write(chr(10))
    return receipt


def previous_stores(legacy, target):
    """Only inspect published C12 caches and the original flat volume layout."""
    legacy, target = checked_root(legacy), checked_root(target)
    if target.exists():
        # The service validates its own binding during init. Never replace a
        # current store or try to infer ancestry from cache timestamps.
        return []
    candidates = [legacy]
    for cache in legacy.parent.iterdir():
        if re.fullmatch('[0-9a-f]{16}', cache.name):
            store = checked_root(cache/'artifacts/service/storage')
            if store != target:
                candidates.append(store)
    return [store for store in candidates if store.is_dir()]


def select_store(candidates, expected_id):
    expected_id = str(UUID(str(expected_id)))
    matches = [store for store in candidates if identity(store) == expected_id]
    if not matches:
        raise ValueError('Previous storage and database identity disagree')
    if len(matches) == 1:
        return matches[0]
    # Copies retain their UUID. Only follow receipts between known stores.
    # Recheck each source against its snapshot to detect edits after rollback.
    paths = {str(store): store for store in matches}
    parents = {}
    for store in matches:
        path = checked_root(store.with_name('legacy-storage-migration-v1.json'))
        if not path.exists():
            continue
        if not path.is_file() or path.stat().st_size > 65536:
            raise ValueError('Invalid storage migration receipt: ' + str(path))
        receipt = json.loads(path.read_text('utf8'))
        origin = receipt.get('source') if isinstance(receipt, dict) else None
        source = paths.get(origin) if isinstance(origin, str) else None
        if source is None or source == store or receipt != copy_receipt(
                source, store, expected_id, inventory(source)):
            raise ValueError('Invalid storage migration receipt or changed source: ' + str(path))
        parents[store] = source

    # The sole leaf must trace back to every candidate exactly once.
    leaves = set(matches) - set(parents.values())
    if len(leaves) == 1:
        latest = current = leaves.pop()
        seen = set()
        while current is not None and current not in seen:
            seen.add(current)
            current = parents.get(current)
        if current is None and len(seen) == len(matches):
            return latest
    raise ValueError('Multiple previous storage directories match the database '
                     'without a single verified migration chain: ' + ', '.join(map(str, matches)))


def migrate_database_storage(legacy, settings):
    import fcntl
    import psycopg
    legacy, target = checked_root(legacy), checked_root(settings.root)
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with checked_root(target.with_name('legacy-storage-migration.lock')).open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        candidates = previous_stores(legacy, target)
        if not candidates:
            return
        with psycopg.connect(settings.dsn, connect_timeout=5) as database:
            database.execute("SET statement_timeout = '10s'")
            if not database.execute("SELECT to_regclass('cad_service_v1.storage_binding')").fetchone()[0]:
                raise ValueError('Legacy storage requires its matching existing database')
            bound = database.execute('SELECT storage_id FROM cad_service_v1.storage_binding WHERE singleton').fetchone()
            if not bound:
                raise ValueError('Previous storage requires its matching existing database')
            source = select_store(candidates, bound[0])
            if not target.exists():
                active = database.execute("SELECT count(*) FROM cad_service_v1.runs WHERE status IN ('queued','running')").fetchone()[0]
                if active:
                    raise ValueError('Finish legacy queued/running jobs before migration')
            proof = copy_storage(source, target, bound[0])
        print('V36 storage migration: ' + json.dumps(proof, sort_keys=True), flush=True)
