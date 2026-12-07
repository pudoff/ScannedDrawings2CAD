"""Native Linux V36 IO-guard service; the original C12 runs in its retained root."""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('src','scripts','runtime/algorithm-deps',
    'artifacts/service-runtime-v1/deps','artifacts/cv-skeleton-runtime-v1/deps')]


class LocalOperator:
    """Only for an explicitly loopback-published port; ignore forwarded headers."""
    def __init__(self,app):self.app=app
    async def __call__(self,scope,receive,send):
        if scope['type']=='http':scope={**scope,'client':('127.0.0.1',0)}
        await self.app(scope,receive,send)


def configure_storage():
    from cad_recovery.retained_numerical_runtime_v1 import workspace_artifacts,service_storage
    raw=os.environ.get('CAD_SERVICE_STORAGE','').strip()
    path=Path(raw) if raw else workspace_artifacts(ROOT)/'service/storage'
    if not path.is_absolute():path=ROOT/path
    os.environ['CAD_SERVICE_STORAGE']=str(service_storage(ROOT,path))
    os.environ['CAD_DEMO_OCR_MODELS']=str(ROOT/'artifacts/models/ppocr-v5')


def main(mode):
    from cad_recovery.unified_service_runtime_v1 import verify
    proof=verify(ROOT)
    from cad_recovery import compact_runtime_v1
    if compact_runtime_v1._active is not None:
        raise ValueError('Outer Linux runtime must not activate historical profile adapters')
    if mode=='check':
        import json
        print(json.dumps(proof));return
    configure_storage()
    from cad_recovery.unified_service_entry_v1 import settings_from_environment
    settings=settings_from_environment()
    import psycopg
    with psycopg.connect(settings.dsn,connect_timeout=5) as database:
        if database.execute('SHOW server_version_num').fetchone()[0]!='180006':
            raise ValueError('Require isolated PostgreSQL 18.6')
    if mode=='init':
        from cad_recovery.service_unified_v1 import initialize
        initialize(settings);print('Initialized separate Linux IO-guard DB/storage.');return
    if mode=='web':
        import uvicorn
        from cad_recovery.service_unified_v1.api import create_web_app
        app=create_web_app(settings)
        if os.environ.get('CAD_DOCKER_LOCAL_OPERATOR')=='1':app=LocalOperator(app)
        uvicorn.run(app,host='0.0.0.0',port=8000,proxy_headers=False,server_header=False,limit_concurrency=16);return
    from cad_recovery.correction_loop_v1 import run
    if mode=='worker':
        from cad_recovery.service_unified_v1.worker import process_once
        process=process_once
    else:
        from cad_recovery.service_unified_v1.queue import Queue
        from cad_recovery.web_c12_upload_v1 import Storage
        from cad_recovery.cad_editor_service_geometry_v1 import install
        from cad_recovery.cad_editor_store_v1 import EditorStore
        from cad_recovery.cad_editor_learning_v1 import process_once
        install();store=EditorStore(Queue(settings));store.initialize();files=Storage(settings)
        process=lambda configured:process_once(store,files)
    run(settings,process=process,label='V36 Linux IO guard '+mode,sleep=lambda seconds:time.sleep(max(2.,seconds)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('check','init','web','worker','trainer'))
    main(parser.parse_args().mode)
