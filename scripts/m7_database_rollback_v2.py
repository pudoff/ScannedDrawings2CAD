"""Optimization-safe synthetic M2 -> V36 PostgreSQL/storage QA rehearsal (V2).

This is a QA script, not a production backup utility. It creates a new local
PostgreSQL cluster, never opens a supplied cluster and never deletes databases.
No conversion, model training, service launcher or Docker commands are used.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dump(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=str)
        stream.write('\n')


def paths(runtime, source):
    return [source/'src', runtime/'runtime/algorithm-deps',
            runtime/'artifacts/cv-skeleton-runtime-v1/deps',
            runtime/'artifacts/service-runtime-v1/deps']


def tree(root):
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or path.is_junction():
            raise ValueError('Linked storage is not allowed in this rehearsal')
        if path.is_file():
            result[path.relative_to(root).as_posix()] = dict(
                size=path.stat().st_size, sha256=sha(path.read_bytes()))
    return result


def normalize(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'), default=str)


def database_snapshot(dsn):
    import psycopg
    from psycopg import sql
    tables, sequences = {}, {}
    with psycopg.connect(dsn) as db:
        rows = db.execute("SELECT schemaname,tablename FROM pg_tables WHERE schemaname LIKE 'cad_%' ORDER BY 1,2").fetchall()
        for schema, table in rows:
            values = db.execute(sql.SQL('SELECT to_jsonb(t) FROM {}.{} t').format(
                sql.Identifier(schema), sql.Identifier(table))).fetchall()
            encoded = sorted(normalize(row[0]) for row in values)
            tables[schema+'.'+table] = dict(count=len(encoded), sha256=sha('\n'.join(encoded).encode()))
        for schema, name in db.execute("SELECT schemaname,sequencename FROM pg_sequences WHERE schemaname LIKE 'cad_%' ORDER BY 1,2"):
            sequences[schema+'.'+name] = db.execute(sql.SQL('SELECT last_value,is_called FROM {}.{}').format(
                sql.Identifier(schema), sql.Identifier(name))).fetchone()
        columns = db.execute("SELECT table_schema,table_name,column_name,ordinal_position,data_type,is_nullable,column_default,is_identity,identity_generation FROM information_schema.columns WHERE table_schema LIKE 'cad_%' ORDER BY 1,2,4").fetchall()
        constraints = db.execute("SELECT n.nspname,c.relname,con.conname,pg_get_constraintdef(con.oid) FROM pg_constraint con JOIN pg_class c ON c.oid=con.conrelid JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname LIKE 'cad_%' ORDER BY 1,2,3").fetchall()
        indexes = db.execute("SELECT schemaname,tablename,indexname,indexdef FROM pg_indexes WHERE schemaname LIKE 'cad_%' ORDER BY 1,2,3").fetchall()
    return dict(tables=tables, sequences=sequences, schema_sha256=sha(normalize([columns,constraints,indexes]).encode()))


@contextmanager
def editor(settings, queue, storage):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from cad_recovery.cad_editor_api_v1 import install
    app = FastAPI()
    install(app, settings, dict(queue=queue, storage=storage))
    with TestClient(app, client=('127.0.0.1', 50331)) as client:
        yield client


def checked(response):
    if response.status_code != 200:
        raise AssertionError(f'Editor returned HTTP {response.status_code}: {response.text[:400]}')
    return response


def zip_entries(data):
    with ZipFile(io.BytesIO(data)) as archive:
        return {name: sha(archive.read(name)) for name in sorted(archive.namelist())}


def read_fixture(settings, queue, files, fixture):
    from cad_recovery.cad_editor_store_v1 import EditorStore
    route = fixture['route']
    run = queue.run(fixture['job'], 1)
    manifest_path, manifest = files.manifest(run)
    artifacts = {}
    for entry in manifest['files']:
        path, verified = files.artifact(run, entry['id'])
        artifacts[verified['filename']] = sha(path.read_bytes())
    with editor(settings, queue, files) as client:
        view = checked(client.get(route)).json()
        publication = fixture['publication']
        corrected = checked(client.get(publication['download_url'])).content
        pair = checked(client.get(publication['training_pair_url'])).content
        texts = sorted(e.get('props', {}).get('text', '') for e in view['entities'] if e['type'] == 'TEXT')
        pairs = checked(client.get('/v1/cad-editor/training/pairs')).json()
    with queue.connect() as db:
        model = EditorStore(queue).model(db)
    return dict(profile=run['options']['profile'], binding=run['options']['_profile_binding'],
                manifest_sha256=sha(manifest_path.read_bytes()), artifacts=artifacts,
                revision_id=view['revision_id'], corrected_sha256=sha(corrected),
                pair_members=zip_entries(pair), texts=texts, pair_count=len(pairs['pairs']),
                model_sha256=sha(normalize(model).encode()))


def phase(args):
    sys.path[:0] = [str(p) for p in paths(args.runtime, args.source)]
    import psycopg
    from psycopg.conninfo import make_conninfo
    from cad_recovery.service_v1.config import Settings
    from cad_recovery.service_profiles_v21.queue import Queue as LegacyQueue
    from cad_recovery.service_v1.queue import Queue as BaseQueue
    from cad_recovery.service_profiles_v10.storage import Storage
    from cad_recovery.web_v1.reviews import Reviews, ReviewInput
    from cad_recovery.web_correction_store_v2 import CorrectionStore
    from cad_recovery.web_tables_store_v2 import TableStore
    from cad_recovery.cad_editor_store_v1 import EditorStore
    conf = json.loads(args.connection.read_text('utf-8'))
    dsn = make_conninfo(**conf, dbname=args.database)
    settings = Settings(args.storage, dsn, lease_seconds=300)
    queue = LegacyQueue(settings)
    files = Storage(settings)
    if args.phase == 'seed':
        queue.initialize()
        queue.bind_storage()
        Reviews(settings).initialize()
        CorrectionStore(queue).initialize()
        TableStore(queue).initialize()
        EditorStore(queue).initialize()
        import ezdxf
        from PIL import Image, ImageDraw
        from cad_recovery.service_v1.storage import write_json
        image = Image.new('L', (220,80), 255)
        draw = ImageDraw.Draw(image)
        draw.line((15,20,185,20), fill=0, width=5)
        draw.line((15,40,185,40), fill=0, width=1)
        raster = io.BytesIO()
        image.save(raster, format='PNG')
        async def chunks():
            yield raster.getvalue()
        record = asyncio.run(files.upload('m7-synthetic-lines.png', chunks()))
        binding = dict(schema_version='m7-synthetic-history/1.0',name='native_cad_objects_draft',
                       sha256=sha(b'm7 synthetic historical binding; no inference'))
        created = BaseQueue.create(queue, record, dict(profile=binding['name'], image_dpi=200.,_profile_binding=binding))
        with queue.connect() as db:
            run = db.execute("UPDATE cad_service_v1.runs SET status='running',owner=%s,lease_until=clock_timestamp()+interval '300 seconds',attempts=1 WHERE id=%s RETURNING *", (uuid4(),created['id'])).fetchone()
        folder = files.attempt(run)
        output = folder/'output'
        output.mkdir()
        doc = ezdxf.new('R2010')
        for layer in ('PART_CV','CAD_THIN'):
            doc.layers.new(layer)
        line = doc.modelspace().add_line((15,59),(185,59),dxfattribs={'layer':'CAD_THIN'})
        doc.modelspace().add_line((15,39),(185,39),dxfattribs={'layer':'PART_CV'})
        text = doc.modelspace().add_text('M7 automatic fixture',dxfattribs={'insert':(5,5),'height':2})
        stream = io.StringIO()
        doc.write(stream)
        (output/'page-001.dxf').write_bytes(stream.getvalue().encode('utf-8'))
        (output/'page-001-source.png').write_bytes(raster.getvalue())
        write_json(output/'report.json',dict(source_sha256=record['input_sha256'],
            fixture='synthetic; manually constructed result; no conversion executed',
            pages=[dict(preprocessing=dict(input_size_px=[220,80],processed_size_px=[220,80],
                transforms=dict(input_to_processed=[[1,0,0],[0,1,0],[0,0,1]])))]))
        summary = dict(page_count=1,status='review_required')
        manifest = files.seal(folder,summary)
        require(BaseQueue.finish(queue, run, manifest=manifest, summary=summary), 'M7 QA invariant failed (original v1 line 184)')
        fixture = dict(job=record['id'],route=f"/v1/jobs/{record['id']}/versions/1/pages/0/cad-editor",text_id=text.dxf.handle)
        with editor(settings,queue,files) as client:
            view = checked(client.get(fixture['route'])).json()
            payload = dict(id=str(uuid4()),parent=view['revision_id'],manifest_sha=view['manifest_sha'],
                base_dxf_sha=view['base_dxf_sha'],reviewed=False,operations=[
                    dict(op='update',id=line.dxf.handle,attrs={'layer':'PART_CV'}),
                    dict(op='update',id=text.dxf.handle,props={'text':'M7 edited in M2'})])
            fixture['publication'] = checked(client.put(fixture['route'],json=payload)).json()
            require(checked(client.put(fixture['route'], json=payload)).json() == fixture['publication'], 'M7 QA invariant failed (original v1 line 193)')
        Reviews(settings).add(record['id'],1,ReviewInput(note='M7 synthetic editor migration fixture'))
        with queue.connect() as db:
            db.execute("INSERT INTO cad_editor_v1.training_runs(fingerprint,pairs,report,model) VALUES(%s,%s,%s,%s)",
                ('m7-synthetic-ledger-only',queue.json([fixture['publication']['revision_id']]),
                 queue.json(dict(fixture=True,trained=False,quality_accepted=False)),
                 queue.json(dict(fixture=True,purpose='Preserve a model JSON blob; never run predictions'))))
        dump(args.fixture,fixture)
    else:
        fixture = json.loads(args.fixture.read_text('utf-8'))
    before = database_snapshot(dsn)
    if args.phase == 'migrate':
        from cad_recovery.service_unified_v1 import initialize
        queue = initialize(settings)
        first = database_snapshot(dsn)
        queue = initialize(settings)
        require(first == database_snapshot(dsn) == before, 'M7 QA invariant failed (original v1 line 209)')
    if args.phase == 'post_edit':
        from cad_recovery.service_unified_v1 import initialize
        queue = initialize(settings)
        with editor(settings,queue,files) as client:
            view = checked(client.get(fixture['route'])).json()
            payload = dict(id=str(uuid4()),parent=view['revision_id'],manifest_sha=view['manifest_sha'],
                base_dxf_sha=view['base_dxf_sha'],reviewed=False,operations=[
                    dict(op='update',id=fixture['text_id'],props={'text':'M7 edited after V36 migration'})])
            new = checked(client.put(fixture['route'],json=payload)).json()
        fixture = {**fixture,'publication':new}
        dump(args.output.with_name('post-edit-fixture.json'),fixture)
    if args.phase == 'queue_boundary':
        from cad_recovery.unified_service_profile_v1 import resolve_profile
        from cad_recovery.service_unified_v1.queue import Queue as UnifiedQueue
        binding = resolve_profile()
        old_pending = BaseQueue.new_version(queue,fixture['job'],{'profile':'native_cad_objects_draft','_profile_binding':{'name':'native_cad_objects_draft'}})
        unified_pending = BaseQueue.new_version(queue,fixture['job'],{'profile':binding['name'],'_profile_binding':binding})
        accepted = UnifiedQueue(settings).claim()
        require(str(accepted['id']) == str(unified_pending['id']), 'M7 QA invariant failed (original v1 line 228)')
        require(queue.run(fixture['job'], old_pending['version'])['status'] == 'queued', 'M7 QA invariant failed (original v1 line 229)')
        # Return only this synthetic row to queued; no worker exists in this QA cluster.
        with queue.connect() as db:
            db.execute("UPDATE cad_service_v1.runs SET status='failed',error=%s,owner=NULL,lease_until=NULL WHERE id=%s",(queue.json({'code':'m7_fixture_only'}),old_pending['id']))
            db.execute("UPDATE cad_service_v1.runs SET status='queued',owner=NULL,lease_until=NULL WHERE id=%s",(unified_pending['id'],))
        # Old implementation is exercised separately by the old_claim phase.
        dump(args.output,dict(unified_claim_only_own_profile=True,optimization=sys.flags.optimize,pending_id=str(unified_pending['id']),
                              pending_version=unified_pending['version'],snapshot=database_snapshot(dsn)))
        return
    if args.phase == 'old_claim':
        result = queue.claim()
        require(result and result['options']['profile'] == 'native_cad_unified_draft', 'M7 QA invariant failed (original v1 line 240)')
        dump(args.output,dict(old_worker_claims_unified_job=True,optimization=sys.flags.optimize,profile=result['options']['profile'],
                              run_id=str(result['id']),safe_same_queue_rollback=False))
        return
    queue.bind_storage()
    readback = read_fixture(settings,queue,files,fixture)
    modules = {}
    for name in ('cad_recovery.cad_editor_api_v1','cad_recovery.cad_editor_store_v1',
                 'cad_recovery.service_profiles_v21.queue','cad_recovery.service_v1.queue'):
        path = Path(sys.modules[name].__file__).resolve()
        require(path.is_relative_to(args.source.resolve()), 'M7 QA invariant failed (original v1 line 250)')
        modules[name] = dict(path=str(path),sha256=sha(path.read_bytes()))
    dump(args.output,dict(phase=args.phase,optimization=sys.flags.optimize,source_root=str(args.source),module_pins=modules,
                         snapshot=database_snapshot(dsn),storage=tree(args.storage),readback=readback))


def main(args):
    if args.output.exists():
        raise ValueError('Evidence destination must not exist; old evidence is immutable')
    args.output.mkdir(parents=True)
    root = args.output.resolve()
    runtime = args.runtime.resolve()
    legacy = args.legacy_source.resolve()
    sys.path[:0] = [str(p) for p in paths(runtime,runtime)]
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo
    binaries = runtime/'artifacts/service-postgres-v1/pgsql/bin'
    data = root/'postgres/data'
    data.parent.mkdir()
    password = secrets.token_hex(24)
    pw = root/'init-password.txt'
    pw.write_text(password,encoding='utf-8')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    passfile = root/'private-pgpass.conf'
    passfile.write_text(f'127.0.0.1:{port}:*:m7_owner:{password}\n',encoding='utf-8')
    del password
    config = dict(host='127.0.0.1',port=port,user='m7_owner',passfile=str(passfile),connect_timeout=15)
    connection = root/'connection.json'
    dump(connection,config)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('PG','CAD_')) and k not in ('PYTHONPATH','PYTHONHOME')}
    env['PGPASSFILE'] = str(passfile)
    def command(cmd,label,timeout=120):
        result = subprocess.run([str(x) for x in cmd],env=env,capture_output=True,timeout=timeout)
        (root/(label+'.stdout.log')).write_bytes(result.stdout)
        (root/(label+'.stderr.log')).write_bytes(result.stderr)
        if result.returncode:
            raise RuntimeError(f'{label} failed, see its isolated diagnostic log')
        return result
    command([binaries/'initdb.exe','-D',data,'-U','m7_owner','--pwfile',pw,'--auth-host=scram-sha-256','--auth-local=scram-sha-256','--encoding=UTF8','--locale=C'],'initdb')
    pw.unlink()
    log = (root/'postgres.log').open('xb')
    proc = subprocess.Popen([str(binaries/'postgres.exe'),'-D',str(data),'-h','127.0.0.1','-p',str(port),
        '-c','shared_buffers=32MB','-c','max_connections=30','-c','fsync=on','-c','full_page_writes=on'],
        stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    dump(root/'ownership.json',dict(pid=proc.pid,port=port,data_directory=str(data),new_cluster=True,production_data=False))
    admin = make_conninfo(**config,dbname='postgres')
    try:
        deadline = time.monotonic()+60
        while True:
            if proc.poll() is not None:
                raise RuntimeError('Owned PostgreSQL exited during startup')
            try:
                with psycopg.connect(admin) as db:
                    actual = Path(db.execute('SHOW data_directory').fetchone()[0]).resolve()
                    version = db.execute('SHOW server_version').fetchone()[0]
                    require(actual == data.resolve() and version.startswith('18.6'), 'M7 QA invariant failed (original v1 line 308)')
                break
            except psycopg.OperationalError:
                if time.monotonic()>deadline:
                    raise RuntimeError('Owned PostgreSQL readiness timeout') from None
                time.sleep(.5)
        names = ['m7_seed','m7_migrated','m7_rollback','m7_boundary']
        with psycopg.connect(admin,autocommit=True) as db:
            for name in names:
                db.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        fixture = root/'fixture.json'
        script = Path(__file__).resolve()
        phase_modes=[]
        def run_phase(label,source,database,storage,fixture_path=fixture):
            report = root/(label+'.json')
            mode = label.split('-')[0]
            command([sys.executable,'-I','-S','-B',*(['-O'] if sys.flags.optimize else []),script,'--phase',mode,'--runtime',runtime,'--source',source,
                     '--connection',connection,'--database',database,'--storage',storage,
                     '--fixture',fixture_path,'--output',report],label,180)
            value=json.loads(report.read_text('utf-8'))
            require(value['optimization']==sys.flags.optimize,'QA phase optimization differs from parent')
            phase_modes.append(dict(phase=label,optimization=value['optimization']))
            return value
        storage = root/'storage-seed'
        seed = run_phase('seed',legacy,'m7_seed',storage)
        before = tree(storage)
        backup = root/'before-upgrade.dump'
        command([binaries/'pg_dump.exe','-h','127.0.0.1','-p',port,'-U','m7_owner','-d','m7_seed',
                 '--format=custom','--no-owner','--no-acl','--file',backup],'dump-before')
        archive = root/'before-upgrade-storage.zip'
        with ZipFile(archive,'x',ZIP_DEFLATED) as bundle:
            for name in before:
                bundle.write(storage/name,name)
        require(before == tree(storage), 'M7 QA invariant failed (original v1 line 337)')
        dump(root/'backup-manifest.json',dict(database='m7_seed',quiescent=True,writers=0,
             dump_sha256=sha(backup.read_bytes()),storage_archive_sha256=sha(archive.read_bytes()),
             files=before,snapshot=seed['snapshot'],runtime_source=str(legacy),
             fixture_only=True,no_live_pgdata_copy=True))
        def restore(database,folder):
            require(not folder.exists(), 'M7 QA invariant failed (original v1 line 343)')
            folder.mkdir()
            with ZipFile(archive) as bundle:
                for entry in bundle.infolist():
                    target = (folder/entry.filename).resolve()
                    if not target.is_relative_to(folder.resolve()) or target == folder.resolve():
                        raise ValueError('Unsafe archive member')
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with target.open('xb') as stream:
                        stream.write(bundle.read(entry))
            require(tree(folder) == before, 'M7 QA invariant failed (original v1 line 353)')
            command([binaries/'pg_restore.exe','-h','127.0.0.1','-p',port,'-U','m7_owner','-d',database,
                     '--exit-on-error','--single-transaction','--no-owner','--no-privileges',backup],'restore-'+database)
        migrated_storage = root/'storage-migrated'
        restore('m7_migrated',migrated_storage)
        restored = run_phase('read-restored',legacy,'m7_migrated',migrated_storage)
        require(restored['snapshot'] == seed['snapshot'] and restored['readback'] == seed['readback'], 'M7 QA invariant failed (original v1 line 359)')
        migrated = run_phase('migrate',runtime,'m7_migrated',migrated_storage)
        require(migrated['snapshot'] == seed['snapshot'] and migrated['readback'] == seed['readback'], 'M7 QA invariant failed (original v1 line 361)')
        old_read = run_phase('read-old-after-migration',legacy,'m7_migrated',migrated_storage)
        require(old_read['snapshot'] == seed['snapshot'] and old_read['readback'] == seed['readback'], 'M7 QA invariant failed (original v1 line 363)')
        post = run_phase('post_edit',runtime,'m7_migrated',migrated_storage)
        require(post['readback']['revision_id'] != seed['readback']['revision_id'], 'M7 QA invariant failed (original v1 line 365)')
        require(post['readback']['artifacts'] == seed['readback']['artifacts'], 'M7 QA invariant failed (original v1 line 366)')
        newer = root/'after-upgrade.dump'
        command([binaries/'pg_dump.exe','-h','127.0.0.1','-p',port,'-U','m7_owner','-d','m7_migrated',
                 '--format=custom','--no-owner','--no-acl','--file',newer],'dump-after')
        rollback_storage = root/'storage-rollback'
        restore('m7_rollback',rollback_storage)
        rolled = run_phase('read-rollback',legacy,'m7_rollback',rollback_storage)
        require(rolled['snapshot'] == seed['snapshot'] and rolled['readback'] == seed['readback'], 'M7 QA invariant failed (original v1 line 373)')
        preserved = run_phase('read-new-preserved',runtime,'m7_migrated',migrated_storage,root/'post-edit-fixture.json')
        require(preserved['snapshot'] == post['snapshot'] and preserved['readback'] == post['readback'], 'M7 QA invariant failed (original v1 line 375)')
        boundary_storage = root/'storage-boundary'
        restore('m7_boundary',boundary_storage)
        boundary = run_phase('queue_boundary',runtime,'m7_boundary',boundary_storage)
        hazard = run_phase('old_claim',legacy,'m7_boundary',boundary_storage)
        dump(root/'result.json',dict(status='PASS',rehearsal_version='m7-QA/2.0-explicit-checks',optimization=sys.flags.optimize,phase_modes=phase_modes,scope='synthetic M2/M5 schema and storage migration/restore; no inference',
            postgres_version=version,seed_tables=seed['snapshot']['tables'],sequence_restore=True,
            storage_files=len(before),storage_bytes=sum(x['size'] for x in before.values()),
            migrate_twice_unchanged=True,old_reader_after_migration=True,rollback_backup_verified=True,
            new_revision_preserved_separately=True,after_upgrade_dump_sha256=sha(newer.read_bytes()),
            automatic_artifacts_unchanged=True,unified_ignores_legacy_jobs=boundary['unified_claim_only_own_profile'],
            direct_same_queue_rollback_safe=False,legacy_claims_unified=hazard['old_worker_claims_unified_job'],
            retained_databases=names,models_trained=False,production_data=False,linux_qualified=False))
    finally:
        # The retained process and its exact PID file identify only this new cluster.
        pidfile = data/'postmaster.pid'
        if proc.poll() is None and pidfile.exists() and int(pidfile.read_text('utf-8').splitlines()[0])==proc.pid:
            command([binaries/'pg_ctl.exe','-D',data,'-m','fast','-w','-t','60','stop'],'stop-owned',90)
        proc.wait(timeout=60)
        log.close()
        dump(root/'stop-receipt.json',dict(pid=proc.pid,exit_code=proc.returncode,postmaster_pid_removed=not pidfile.exists(),
                                         data_retained=data.is_dir(),only_owned_cluster_stopped=True))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--legacy-source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=['seed','read','migrate','post_edit','queue_boundary','old_claim'])
    for option in ('source','connection','storage','fixture'):
        parser.add_argument('--'+option,type=Path)
    parser.add_argument('--database')
    options = parser.parse_args()
    if options.phase:
        phase(options)
    elif options.legacy_source:
        main(options)
    else:
        parser.error('--legacy-source is required for a rehearsal')
