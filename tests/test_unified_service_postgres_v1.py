"""Opt-in real PostgreSQL integration tests; never use a user's service database.

Run with the M5 harness and its owned-cluster connection file. Each test creates
a fresh database and artifact folder, retained for audit. No database is dropped.
"""
import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get('CAD_M5_CONNECTION_FILE'),
                                reason='requires the explicitly owned M5 PostgreSQL cluster')


@pytest.fixture
def system(monkeypatch):
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from cad_recovery.service_v1.config import Settings
    from cad_recovery.service_v1.queue import Queue as BaseQueue
    from cad_recovery.service_v1.storage import Storage
    from cad_recovery.cad_editor_store_v1 import EditorStore
    from cad_recovery.web_v1.reviews import Reviews
    from cad_recovery.web_correction_store_v2 import CorrectionStore
    from cad_recovery.web_tables_store_v2 import TableStore
    from cad_recovery.service_unified_v1 import initialize

    config_path = Path(os.environ['CAD_M5_CONNECTION_FILE']).resolve()
    config = json.loads(config_path.read_text('utf-8'))
    ownership = json.loads(config_path.with_name('pg-ownership.json').read_text('utf-8'))
    assert config['pid'] == ownership['pid'] and not ownership['stopped']
    params = conninfo_to_dict(config['dsn'])
    assert params['host'] == '127.0.0.1' and int(params['port']) == ownership['port']
    # Keep secrets out of pytest tracebacks on a transient Windows backend start timeout.
    password = params.pop('password')
    passfile = config_path.with_name('pg-test-password.conf')
    passfile.write_text(f"127.0.0.1:{params['port']}:*:{params['user']}:{password}\n", encoding='utf-8')
    params['passfile'] = str(passfile)
    del password
    name = 'm5_regression_' + uuid4().hex[:12]
    with psycopg.connect(make_conninfo(**params), autocommit=True, connect_timeout=15) as db:
        assert db.execute('SHOW data_directory').fetchone()[0].replace('\\', '/').lower() == ownership['data_directory'].replace('\\', '/').lower()
        assert db.execute('SHOW server_version').fetchone()[0].startswith('18.6')
        db.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
    params['dbname'] = name
    work = Path(__file__).resolve().parents[1]
    # This database suite tests SQL scope, not the distribution hash admission.
    # The separately staged HTTP/worker proof performs full release verification.
    numerical = json.loads((work/'configs/unified-numerical-v2.json').read_text('utf-8'))
    compact = json.loads((work/'configs/unified-numerical-v3.json').read_text('utf-8'))
    from cad_recovery.service_unified_v1 import queue as unified_queue
    def numerical_binding(name):
        return {numerical['name']:numerical,compact['name']:compact}[name]
    monkeypatch.setattr(unified_queue, 'resolve_profile', numerical_binding)
    settings = Settings(work / 'artifacts/m5-service-tests' / name, make_conninfo(**params), lease_seconds=300)
    queue = initialize(settings)
    files = Storage(settings)
    stores = [Reviews(settings), CorrectionStore(queue), TableStore(queue), EditorStore(queue)]
    result = SimpleNamespace(queue=queue, files=files, settings=settings, stores=stores, database=name, numerical=numerical,
                             evidence=[], root=config_path.parent)
    yield result
    (result.root / ('pg-result-' + name + '.json')).write_text(json.dumps(dict(
        database=name, storage=str(settings.root), evidence=result.evidence), ensure_ascii=False, indent=2), encoding='utf-8')


def source_image(size=(220, 80), tag='fixture', *, jpeg=False):
    from PIL import Image, ImageDraw, PngImagePlugin
    image = Image.new('L', size, 255)
    draw = ImageDraw.Draw(image)
    draw.line((15, 20, 185, 20), fill=0, width=5)
    draw.line((15, 40, 185, 40), fill=0, width=1)
    stream = io.BytesIO()
    if jpeg:
        image.save(stream, format='JPEG')
    else:
        info = PngImagePlugin.PngInfo()
        info.add_text('m5_fixture', tag)
        image.save(stream, format='PNG', pnginfo=info)
    return stream.getvalue()


def make_page(system, *, raster=None, original=None, size=(220, 80), profile='native_cad_draft'):
    import ezdxf
    from cad_recovery.service_v1.queue import Queue as BaseQueue
    from cad_recovery.service_v1.storage import write_json
    from cad_recovery.cad_editor_store_v1 import digest
    raster = raster if raster is not None else source_image(size)
    original = original if original is not None else raster
    async def chunks():
        yield original
    record = asyncio.run(system.files.upload('m5-fixture.png', chunks()))
    created = BaseQueue.create(system.queue, record, {'profile': profile, 'image_dpi': 200.,
                                           '_profile_binding': {'schema_version': 'historical-proof/1.0', 'name': profile}})
    # Claim only this fixture. Other legacy pending jobs can coexist without test-order coupling.
    owner = uuid4()
    with system.queue.connect() as db:
        run = db.execute("UPDATE cad_service_v1.runs SET status='running',owner=%s,lease_until=clock_timestamp()+interval '60 seconds',attempts=1 WHERE id=%s RETURNING *",
                         (owner, created['id'])).fetchone()
    folder = system.files.attempt(run)
    output = folder / 'output'
    output.mkdir()
    doc = ezdxf.new('R2010')
    for layer in ('PART_CV', 'CAD_THIN'):
        doc.layers.new(layer)
    h = size[1]
    thick = doc.modelspace().add_line((15, h-1-20), (185, h-1-20), dxfattribs={'layer': 'CAD_THIN'})
    thin = doc.modelspace().add_line((15, h-1-40), (185, h-1-40), dxfattribs={'layer': 'PART_CV'})
    text = doc.modelspace().add_text('old', dxfattribs={'insert': (5, 5), 'height': 2})
    doc.saveas(output / 'page-001.dxf')
    (output / 'page-001-source.png').write_bytes(raster)
    report = dict(source_sha256=record['input_sha256'], pages=[dict(preprocessing=dict(
        input_size_px=list(size), processed_size_px=list(size), transforms=dict(input_to_processed=[[1,0,0],[0,1,0],[0,0,1]])))])
    write_json(output / 'report.json', report)
    summary = dict(page_count=1, status='review_required')
    manifest = system.files.seal(folder, summary)
    assert BaseQueue.finish(system.queue, run, manifest=manifest, summary=summary)
    return SimpleNamespace(job=record['id'], run=run, manifest=manifest, folder=folder,
                           raster=raster, original=original, dxf=(output / 'page-001.dxf').read_bytes(),
                           line1=thick.dxf.handle, line2=thin.dxf.handle, text=text.dxf.handle,
                           route=f"/v1/jobs/{record['id']}/versions/1/pages/0/cad-editor")


@contextmanager
def editor_client(system):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from cad_recovery.cad_editor_api_v1 import install
    app = FastAPI()
    install(app, system.settings, dict(queue=system.queue, storage=system.files))
    with TestClient(app, client=('127.0.0.1', 50331)) as client:
        yield client


def save(client, page, operations, *, reviewed=False, parent='latest', request_id=None):
    current = client.get(page.route)
    assert current.status_code == 200, current.text
    bound = current.json()
    assert {op['id'] for op in operations if 'id' in op} <= {e['id'] for e in bound['entities']}, bound['entities']
    payload = dict(id=request_id or str(uuid4()), parent=bound['revision_id'] if parent == 'latest' else parent,
                   manifest_sha=bound['manifest_sha'], base_dxf_sha=bound['base_dxf_sha'],
                   operations=operations, reviewed=reviewed)
    response = client.put(page.route, json=payload)
    assert response.status_code == 200, response.text
    return response.json(), payload


def labels(page):
    return [dict(op='update', id=page.line1, attrs={'layer': 'PART_CV'}),
            dict(op='update', id=page.line2, attrs={'layer': 'CAD_THIN'})]


def test_real_migrations_preserve_old_versions_and_editor_revisions(system):
    from cad_recovery.web_v1.reviews import ReviewInput
    from cad_recovery.service_unified_v1 import initialize
    page = make_page(system, profile='native_cad_objects_draft')
    with editor_client(system) as client:
        first, payload = save(client, page, labels(page))
        original_download = client.get(first['download_url']).content
        review = system.stores[0].add(page.job, 1, ReviewInput(note='M5 historical review'))
        before = system.queue.run(page.job, 1)
        for _ in range(2):
            initialize(system.settings)
        after = system.queue.run(page.job, 1)
        assert before == after
        assert system.stores[0].list(page.job, 1)[0]['id'] == review['id']
        assert client.get(first['download_url']).content == original_download
        assert client.get(page.route).json()['revision_id'] == first['revision_id']
    with system.queue.connect() as db:
        tables = {r['tablename'] for r in db.execute("SELECT tablename FROM pg_tables WHERE schemaname IN ('cad_service_v1','cad_service_web_v1','cad_corrections_v1','cad_tables_v1','cad_editor_v1')")}
    assert {'documents','runs','reviews','proposals','revisions','training_runs'} <= tables
    system.evidence.append(dict(check='migrations_twice_preserve_legacy', profile=after['options']['profile'],
                                revision_id=first['revision_id'], original_dxf_sha=hashlib.sha256(page.dxf).hexdigest()))


def test_real_startup_ddl_budget_does_not_escape_into_runtime_or_publication(system):
    from cad_recovery.service_unified_v1 import MigrationQueue, Queue, initialize
    from cad_recovery.service_profiles_v12.queue import publication_timeout
    from psycopg.pq import TransactionStatus
    migration = MigrationQueue(system.settings)
    with migration.connect() as db:
        assert db.info.transaction_status == TransactionStatus.IDLE
        assert db.execute('SHOW statement_timeout').fetchone()['statement_timeout'] == '1min'
        assert db.execute('SHOW idle_in_transaction_session_timeout').fetchone()['idle_in_transaction_session_timeout'] == '2min'
    ordinary = initialize(system.settings)
    assert type(ordinary) is Queue and type(system.queue) is Queue
    with ordinary.connect() as db:
        assert db.execute('SHOW statement_timeout').fetchone()['statement_timeout'] == '10s'
        assert db.execute('SHOW idle_in_transaction_session_timeout').fetchone()['idle_in_transaction_session_timeout'] == '15s'
        db.commit()
        with db.transaction():
            assert publication_timeout(db,datetime.now(timezone.utc)+timedelta(seconds=30))
            assert db.execute('SHOW statement_timeout').fetchone()['statement_timeout'] == '2s'
        assert db.execute('SHOW statement_timeout').fetchone()['statement_timeout'] == '10s'
    system.evidence.append(dict(check='DDL_budget_isolation_real_PG', startup_statement_seconds=60,
                                startup_idle_transaction_seconds=120, runtime_statement_seconds=10,
                                runtime_idle_transaction_seconds=15, publication_statement_seconds=2,
                                startup_returned_ordinary_queue=True, automatic_retries=False))


def test_migration_connection_setup_closes_without_replaying_unknown_commit(monkeypatch):
    from cad_recovery.service_unified_v1 import MigrationQueue, Queue
    class LostCommit:
        def __init__(self):
            self.commands=[]
            self.commits=0
            self.closed=False
        def execute(self,command):
            self.commands.append(command)
        def commit(self):
            self.commits+=1
            raise RuntimeError('unknown COMMIT outcome')
        def close(self):
            self.closed=True
    connection=LostCommit()
    calls=[]
    def connect(self):
        calls.append(True)
        return connection
    monkeypatch.setattr(Queue,'connect',connect)
    with pytest.raises(RuntimeError,match='unknown COMMIT'):
        MigrationQueue(SimpleNamespace()).connect()
    assert len(calls)==connection.commits==1 and connection.closed
    assert connection.commands==["SET statement_timeout = '60s'","SET idle_in_transaction_session_timeout = '120s'"]


def test_real_editor_r1_idempotency_history_and_feedback_export(system):
    page = make_page(system)
    with editor_client(system) as client:
        first, payload = save(client, page, labels(page))
        replay = client.put(page.route, json=payload)
        assert replay.status_code == 200 and replay.json() == first
        collision = dict(payload, reviewed=True)
        assert client.put(page.route, json=collision).status_code == 409
        assert sum(e['role_confirmed'] for e in client.get(page.route).json()['entities']) == 2
        second, _ = save(client, page, [dict(op='update', id=page.text, props={'text': 'new'})])
        assert sum(e['role_confirmed'] for e in client.get(page.route).json()['entities']) == 2
        third, _ = save(client, page, [dict(op='update', id=page.line1, props={'end': [184, 59]})])
        assert sum(e['role_confirmed'] for e in client.get(page.route).json()['entities']) == 1
        fourth, _ = save(client, page, [dict(op='update', id=page.line1, confirm_role=True)])
        assert sum(e['role_confirmed'] for e in client.get(page.route).json()['entities']) == 2
        stale = dict(payload, id=str(uuid4()))
        assert client.put(page.route, json=stale).status_code == 409
        old = client.get(first['download_url'])
        assert old.status_code == 200
        with ZipFile(io.BytesIO(client.get(fourth['training_pair_url']).content)) as bundle:
            assert bundle.read('source.png') == page.raster and bundle.read('original.dxf') == page.dxf
            manifest = json.loads(bundle.read('pair.json'))
            assert len(manifest['lineage']) == 3
            assert hashlib.sha256(bundle.read('corrected.dxf')).hexdigest() == fourth['corrected_sha']
        with ZipFile(io.BytesIO(client.get(fourth['download_url']+'?format=zip').content)) as bundle:
            assert 'page-001-edited.dxf' in bundle.namelist()
            assert any(n.endswith('.ttf') for n in bundle.namelist())
    with system.queue.connect() as db:
        assert db.execute('SELECT count(*) AS n FROM cad_editor_v1.revisions').fetchone()['n'] == 4
    assert (page.folder/'output/page-001.dxf').read_bytes() == page.dxf
    system.evidence.append(dict(check='R1_actual_HTTP_and_SQL', confirmation_counts=[2,2,1,2], revisions=4,
                                save_replay='same_revision', changed_payload=409, stale_parent=409, feedback_lineage=3))


def test_real_r2_sql_dedup_ignores_unlabelled_copy_and_excludes_conflicts(system):
    from cad_recovery import cad_editor_learning_v1 as learning
    common = source_image(tag='shared-raster')
    pages = [make_page(system, raster=common, original=source_image(tag='original-'+str(i))) for i in range(3)]
    with editor_client(system) as client:
        first, _ = save(client, pages[0], labels(pages[0]))
        empty, _ = save(client, pages[1], [])
        conflict, _ = save(client, pages[2], [dict(op='update', id=pages[2].line1, attrs={'layer': 'CAD_THIN'}, confirm_role=True)])
    with system.queue.connect() as db:
        rows = db.execute(learning.TRAINING_QUERY).fetchall()
        assert {str(r['id']) for r in rows} == {first['revision_id'], conflict['revision_id']}
        groups = learning.canonical_groups(db.execute(learning.GROUP_QUERY))
        assert len(groups) == 3 and len(set(groups.values())) == 1
        progress = learning.training_progress(db)
        assert progress['label_candidate_documents'] == 1
    assert learning.process_once(system.stores[-1], system.files, minimum=1)
    assert not learning.process_once(system.stores[-1], system.files, minimum=1)
    with system.queue.connect() as db:
        run = db.execute('SELECT pairs,report,model FROM cad_editor_v1.training_runs').fetchone()
    assert run['report']['conflicting_labels'] == 2
    assert sum(p['samples'] for p in run['pairs']) == 1
    assert run['model'] is None
    system.evidence.append(dict(check='R2_actual_SQL_and_trainer', unlabeled_excluded=True, source_groups=3,
                                canonical_groups=1, conflicting_labels=2, retained_samples=1, activation=False))


def test_real_trainer_qualifies_synthetic_candidate_once_and_suggestions_require_save(system):
    from cad_recovery import cad_editor_learning_v1 as learning
    counts = dict(train=0, validation=0, test=0)
    pages = []
    with editor_client(system) as client:
        for index in range(1000):
            data = source_image(tag='split-'+str(index))
            bucket = learning.split(hashlib.sha256(data).hexdigest())
            wanted = dict(train=3, validation=2, test=1)
            if counts[bucket] >= wanted[bucket]:
                continue
            page = make_page(system, raster=data)
            save(client, page, labels(page))
            pages.append(page)
            counts[bucket] += 1
            if counts == wanted:
                break
        assert counts == dict(train=3, validation=2, test=1)
        assert not learning.process_once(system.stores[-1], system.files, minimum=64)
        assert learning.process_once(system.stores[-1], system.files, minimum=6)
        assert not learning.process_once(system.stores[-1], system.files, minimum=6)
        with system.queue.connect() as db:
            run = db.execute('SELECT sequence,report,model FROM cad_editor_v1.training_runs').fetchone()
        assert run['report']['status'] == 'qualified' and run['model'] is not None
        assert run['report']['evaluation']['candidate']['macro_f1'] == 1
        untouched = make_page(system, raster=source_image(tag='suggestions-unedited'))
        before = client.get(untouched.route).json()
        suggestions = client.get(untouched.route+'/suggestions')
        assert suggestions.status_code == 200 and suggestions.json()['status'] == 'available'
        candidates = suggestions.json()['suggestions']
        assert len(candidates) == 2
        after = client.get(untouched.route).json()
        assert before == after and after['revision_id'] is None
        applied, _ = save(client, untouched, [dict(op='update', id=r['id'], attrs={'layer':r['layer']}) for r in candidates])
        assert client.get(untouched.route).json()['revision_id'] == applied['revision_id']
        report = client.get(f"/v1/cad-editor/training/runs/{run['sequence']}")
        assert report.status_code == 200 and report.json()['report']['predictions']
    system.evidence.append(dict(check='synthetic_training_transaction_only_not_quality_claim', split_documents=counts,
                                default_threshold_64_preserved=True, qualified=True, validation_macro_f1=1.,
                                suggestions=2, suggestions_write_nothing=True))


@pytest.mark.parametrize('jpeg', [False, True])
def test_real_r3_large_raster_suggestions_available_or_explicitly_unavailable(system, jpeg):
    from cad_recovery import cad_editor_learning_v1 as learning
    from psycopg.types.json import Jsonb
    # Use the actual model, features and SQL; only the test raster is synthetic.
    base = source_image()
    ink = learning.raster_ink(base)
    import numpy as np
    model = learning.fit([(learning.features([[15,20],[185,20]],np.eye(3),ink),'PART_CV','CAD_THIN'),
                          (learning.features([[15,40],[185,40]],np.eye(3),ink),'CAD_THIN','PART_CV')]*20)
    with system.queue.connect() as db:
        db.execute('INSERT INTO cad_editor_v1.training_runs (fingerprint,pairs,report,model) VALUES (%s,%s,%s,%s)',
                   ('r3-fixture',Jsonb([]),Jsonb({'fixture': True}),Jsonb(model)))
    size = (4001,4001)
    raster = source_image(size, jpeg=jpeg)
    page = make_page(system, raster=raster, original=source_image(tag='r3-original'), size=size)
    with editor_client(system) as client:
        response = client.get(page.route+'/suggestions')
        assert response.status_code == 200
        actual = response.json()
    if jpeg:
        assert actual['status'] == 'raster_unavailable' and actual['suggestions'] == [] and actual['detail']
    else:
        assert actual['status'] == 'available' and len(actual['suggestions']) == 2
    system.evidence.append(dict(check='R3_actual_HTTP_SQL_raster', size=list(size), encoding='JPEG' if jpeg else 'PNG',
                                http_status=200, status=actual['status'], suggestions=len(actual['suggestions'])))


def pending_unified(system):
    from cad_recovery.service_v1.queue import Queue as BaseQueue
    from cad_recovery.unified_service_profile_v1 import NAME
    page = make_page(system)
    BaseQueue.new_version(system.queue, page.job, dict(profile=NAME, _profile_binding=system.numerical))
    run = system.queue.claim()
    assert str(run['job_id']) == page.job and run['version'] == 2
    manifest = dict(path=f"attempts/{run['id']}/{run['owner']}/result-manifest.json", sha256='a'*64)
    summary = dict(processing_profile=run['options']['_profile_binding'], page_count=1)
    return run, manifest, summary


def test_unified_claim_leaves_legacy_jobs_and_expired_owners_untouched(system):
    from cad_recovery.service_v1.queue import Queue as BaseQueue
    from cad_recovery.unified_service_profile_v1 import NAME
    old = make_page(system, profile='native_cad_objects_draft')
    queued = BaseQueue.new_version(system.queue, old.job, dict(profile='native_cad_objects_draft'))
    expired = BaseQueue.new_version(system.queue, old.job, dict(profile='native_cad_objects_draft'))
    wrong_sha = BaseQueue.new_version(system.queue, old.job, dict(profile=NAME, _profile_binding={**system.numerical,'sha256':'0'*64}))
    wrong_expired = BaseQueue.new_version(system.queue, old.job, dict(profile=NAME, _profile_binding={**system.numerical,'sha256':'0'*64}))
    with system.queue.connect() as db:
        db.execute("UPDATE cad_service_v1.runs SET status='running',owner=%s,lease_until=clock_timestamp()-interval '10 seconds',attempts=99 WHERE id=%s",
                   (uuid4(), expired['id']))
        db.execute("UPDATE cad_service_v1.runs SET status='running',owner=%s,lease_until=clock_timestamp()-interval '10 seconds',attempts=99 WHERE id=%s",
                   (uuid4(), wrong_expired['id']))
    before = [system.queue.run(old.job, v) for v in (1,2,3,4,5)]
    run, manifest, summary = pending_unified(system)
    assert run['options']['profile'] == NAME
    assert [system.queue.run(old.job, v) for v in (1,2,3,4,5)] == before
    assert system.queue.cancel(run['job_id'], run['version'])['error']['code'] == 'user_cancelled'
    assert not system.queue.finish(run, manifest=manifest, summary=summary, deadline=datetime.now(timezone.utc)+timedelta(seconds=10))
    assert system.queue.last_publication['write_attempts'] == 1
    assert system.queue.last_publication['readbacks'] == 1
    system.evidence.append(dict(check='unified_claim_scope_and_cancel_fence', old_versions_preserved=5, same_name_wrong_sha_preserved=2,
                                cancelled_worker_cannot_publish=True))


def test_compact_claim_requires_exact_pair_and_preserves_old_default(system):
    from cad_recovery.service_v1.queue import Queue as BaseQueue
    from cad_recovery.unified_service_profile_v1 import NAME,COMPACT_NAME
    work=Path(__file__).resolve().parents[1]
    compact=json.loads((work/'configs/unified-numerical-v3.json').read_text('utf-8'))
    page=make_page(system)
    bad=BaseQueue.new_version(system.queue,page.job,dict(profile=COMPACT_NAME,_profile_binding=system.numerical))
    good=system.queue.new_version(page.job,dict(profile=COMPACT_NAME))
    run=system.queue.claim()
    assert run['id']==good['id'] and run['options']['_profile_binding']==compact
    assert system.queue.run(page.job,bad['version'])['status']=='queued'
    assert system.queue.cancel(page.job,run['version'])['error']['code']=='user_cancelled'
    old=system.queue.new_version(page.job,{})
    default=system.queue.claim()
    assert default['id']==old['id'] and default['options']['profile']==NAME
    assert default['options']['_profile_binding']==system.numerical
    system.queue.cancel(page.job,default['version'])
    system.evidence.append(dict(check='both_profiles_exact_binding_and_default',wrong_pair_unclaimed=True,default_preserved=True))


def test_real_publication_retries_only_acknowledged_update_timeout_rollback(system, monkeypatch):
    run, manifest, summary = pending_unified(system)
    key = ('profile', str(run['id']), str(run['owner']))
    connection = system.queue.connect_worker()
    connection.execute('SET lock_timeout=0')
    connection.commit()
    system.queue._leases[key] = connection
    locker = system.queue.connect()
    locker.execute('SELECT id FROM cad_service_v1.runs WHERE id=%s FOR UPDATE', (run['id'],))
    publish = system.queue._publish_once
    observed = []
    def release_after_acknowledged_rollback(*args):
        outcome = publish(*args)
        observed.append(dict(rollback=outcome.rollback_confirmed, stage=outcome.stage,
                             error=type(outcome.error).__name__ if outcome.error else None))
        if outcome.rollback_confirmed:
            locker.commit()
        return outcome
    monkeypatch.setattr(system.queue, '_publish_once', release_after_acknowledged_rollback)
    try:
        assert system.queue.finish(run, manifest=manifest, summary=summary,
                                   deadline=datetime.now(timezone.utc)+timedelta(seconds=60)), observed
    finally:
        locker.close()
        system.queue.close_heartbeat(run)
    policy = system.queue.last_publication
    assert policy['states'] == ['statement_timeout_rollback_confirmed','published']
    assert policy['write_attempts'] == 2 and policy['readbacks'] == 0
    saved = system.queue.run(run['job_id'],run['version'])
    assert saved['status'] == 'completed' and saved['manifest'] == manifest
    system.evidence.append(dict(check='actual_PG_UPDATE_statement_timeout_rollback_retry', attempts=observed, **policy))


def test_unknown_commit_reads_real_durable_receipt_without_replay(system, monkeypatch):
    import psycopg
    from cad_recovery.publication_queue_v1 import Outcome
    run, manifest, summary = pending_unified(system)
    original = system.queue._publish_once
    calls = []
    def acknowledgement_lost(*args):
        outcome = original(*args)
        assert outcome.accepted and outcome.error is None
        calls.append('actual_commit_then_injected_transport_ACK_loss')
        return Outcome(error=psycopg.OperationalError('M5 injected COMMIT acknowledgement loss'), stage='commit')
    monkeypatch.setattr(system.queue, '_publish_once', acknowledgement_lost)
    try:
        assert system.queue.finish(run, manifest=manifest, summary=summary,
                                   deadline=datetime.now(timezone.utc)+timedelta(seconds=15))
    finally:
        system.queue.close_heartbeat(run)
    policy = system.queue.last_publication
    assert len(calls) == policy['write_attempts'] == 1 and policy['readbacks'] == 1
    assert policy['states'] == ['durable_receipt_confirmed']
    system.evidence.append(dict(check='actual_COMMIT_plus_injected_ACK_loss_real_readback', **policy))


def test_unknown_commit_without_receipt_never_replays_update(system, monkeypatch):
    import psycopg
    from cad_recovery.publication_queue_v1 import Outcome
    run, manifest, summary = pending_unified(system)
    calls = []
    def connection_lost_before_commit(*args):
        connection = system.queue.connect_worker()
        connection.execute("UPDATE cad_service_v1.runs SET status='completed',manifest=%s,summary=%s,owner=NULL,lease_until=NULL WHERE id=%s",
                           (system.queue.json(manifest), system.queue.json(summary), run['id']))
        connection.close()  # No COMMIT: PostgreSQL rolls back this real transaction.
        calls.append('actual_uncommitted_update_then_connection_close')
        return Outcome(error=psycopg.OperationalError('M5 injected unknown COMMIT outcome'), stage='commit')
    monkeypatch.setattr(system.queue, '_publish_once', connection_lost_before_commit)
    with pytest.raises(psycopg.OperationalError, match='unknown COMMIT'):
        system.queue.finish(run, manifest=manifest, summary=summary,
                            deadline=datetime.now(timezone.utc)+timedelta(seconds=15))
    policy = system.queue.last_publication
    assert len(calls) == policy['write_attempts'] == 1 and policy['readbacks'] == 1
    assert policy['states'] == ['uncertain']
    assert system.queue.run(run['job_id'],run['version'])['status'] == 'running'
    system.evidence.append(dict(check='actual_uncommitted_UPDATE_connection_close_no_replay', **policy))


def test_real_cancellation_fences_one_job_and_stops_only_its_owned_process_tree(system):
    import ctypes
    from ctypes import wintypes
    import subprocess
    import sys
    import threading
    import time
    from cad_recovery.worker_attempt_v4 import execute_attempt
    from cad_recovery.worker_contract_v1 import identity_for_run
    from cad_recovery.durable_attempt_budget_v3 import BudgetError
    first, manifest, summary = pending_unified(system)
    second, _, _ = pending_unified(system)
    assert first['id'] != second['id'] and system.queue.heartbeat(second)
    folder = system.files.attempt(first)
    nonce = uuid4().hex
    sibling = subprocess.Popen([sys.executable,'-I','-S','-B','-c','import time; time.sleep(90)'],
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                               stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    observed = {}
    errors = []
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    def stamp(pid):
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            if ctypes.get_last_error() in (87,1168):
                return None
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            created, exited, kernel_time, user_time = [wintypes.FILETIME() for _ in range(4)]
            code = wintypes.DWORD()
            if not kernel.GetProcessTimes(handle,created,exited,kernel_time,user_time) or not kernel.GetExitCodeProcess(handle,code):
                raise ctypes.WinError(ctypes.get_last_error())
            return (created.dwHighDateTime << 32 | created.dwLowDateTime) if code.value == 259 else None
        finally:
            kernel.CloseHandle(handle)
    def cancel_after_spawn():
        try:
            deadline = time.monotonic()+30
            while time.monotonic() < deadline and not (folder/'owned-processes.json').exists():
                time.sleep(.05)
            spawned = json.loads((folder/'owned-processes.json').read_text('utf-8'))
            assert spawned['nonce'] == nonce
            observed.update(spawned)
            observed['identities'] = {str(spawned[k]):stamp(spawned[k]) for k in ('parent','nested')}
            assert all(observed['identities'].values())
            cancelled = system.queue.cancel(first['job_id'],first['version'])
            assert cancelled['error']['code'] == 'user_cancelled'
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=cancel_after_spawn)
    thread.start()
    published = []
    try:
        with pytest.raises(BudgetError) as failed:
            execute_attempt(identity=identity_for_run(first), request={'nonce':nonce}, folder=folder,
                            files=system.files, limits=system.settings,
                            script=system.root/'pg_slow_child.py', heartbeat=lambda:system.queue.heartbeat(first),
                            publish=lambda *args:published.append(args))
        assert failed.value.code == 'lease_lost_or_cancelled'
        thread.join(timeout=35)
        assert not thread.is_alive() and not errors
        assert not published and not system.queue.heartbeat(first)
        assert system.queue.heartbeat(second)
        assert not system.queue.finish(first, manifest=manifest, summary=summary,
                                       deadline=datetime.now(timezone.utc)+timedelta(seconds=30))
        deadline = time.monotonic()+5
        def still_owned(pid):
            return stamp(pid) == observed['identities'][str(pid)]
        while time.monotonic() < deadline and any(still_owned(observed[k]) for k in ('parent','nested')):
            time.sleep(.05)
        assert not any(still_owned(observed[k]) for k in ('parent','nested'))
        assert sibling.poll() is None
        assert system.queue.run(first['job_id'],first['version'])['error']['code'] == 'user_cancelled'
        system.evidence.append(dict(check='actual_SQL_cancel_actual_Windows_owned_tree',
                                    stopped=[observed['parent'],observed['nested']],
                                    independent_sibling_pid=sibling.pid, sibling_survived=True,
                                    other_job_heartbeat=True, published=False))
    finally:
        if sibling.poll() is None:
            sibling.terminate()
            sibling.wait(timeout=10)
        thread.join(timeout=35)
        system.queue.close_heartbeat(first)
        system.queue.close_heartbeat(second)
