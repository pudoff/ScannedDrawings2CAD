"""V35: opt-in C12 Web/worker with retained V33 defaults and documents."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
import os
import subprocess
import sys
import time
import urllib.request
from uuid import uuid4
import run_profiles_v33 as legacy
from run_demo import ROOT,RUNTIME,MODELS,FLAGS,available_port,launcher_lock,stop_child,atomic_control,stop_requested
from profile_database_v2 import start_database,stop_owned_database


def component(mode,port):
    from cad_recovery.service_profiles_v2.config import Settings
    settings=replace(Settings.environment(),lease_seconds=90)
    if mode=='web':
        import uvicorn
        from cad_recovery.publication_service_v1 import create_web_app
        uvicorn.run(create_web_app(settings),host='127.0.0.1',port=port,access_log=False,
            server_header=False,timeout_keep_alive=5,limit_concurrency=16)
    elif mode=='worker':
        from cad_recovery.correction_loop_v1 import run
        from cad_recovery.publication_service_v1 import process_once
        from cad_recovery.publication_runtime_v1 import resolve
        resolve()
        run(settings,process=process_once,label='C12 opt-in and legacy profiles',sleep=lambda s:time.sleep(max(2.,s)))
    else:legacy.component(mode,port)


def check():
    legacy.preflight();legacy.check_workers();legacy.check_uploads();legacy.check_phases()
    from cad_recovery.web_c12_profile_v1 import NAME,resolve_profile
    from cad_recovery.web_c12_assets_v1 import javascript
    from cad_recovery.profile_contract_v9 import DEFINITIONS,verify_models,verify_cv_runtime
    from cad_recovery.worker_attempt_v4 import execute_attempt
    from cad_recovery.service_web_c12_v1 import worker
    from cad_recovery.web_tables_contract_v7 import binding
    from cad_recovery.service_profiles_v25.api import check_assets
    if worker.execute_attempt is not execute_attempt:raise ValueError('C12 attempt engine differs')
    for name in (*DEFINITIONS,NAME):verify_models(resolve_profile(name),MODELS)
    verify_cv_runtime();binding();javascript(check_assets()['app.js'])


def run(args):
    check()
    from cad_recovery.publication_runtime_v1 import resolve
    resolve()
    if args.check:
        print('OK: V35 confirmed-rollback publication, exact COMMIT readback and unchanged C12/V33 profiles verified. No services started.');return
    with launcher_lock():
        available_port(args.port)
        if args.port==args.db_port:raise ValueError('HTTP and database ports must differ')
        os.environ.update(CAD_SERVICE_DSN=f'postgresql://cad_demo@127.0.0.1:{args.db_port}/cad_recovery_profiles_v1',
            CAD_SERVICE_STORAGE=str(ROOT/'artifacts/profile-service-v1/storage'),CAD_SERVICE_TIMEOUT_SECONDS='900',
            CAD_DEMO_OCR_MODELS=str(MODELS),PYTHONIOENCODING='utf-8',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        logs=ROOT/'artifacts/profile-service-v35/logs'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:8]);logs.mkdir(parents=True)
        identifier=uuid4().hex
        state=dict(schema_version='demo-launcher/1.0',id=identifier,status='starting',pid=os.getpid(),
            port=args.port,db_port=args.db_port,logs=str(logs.relative_to(ROOT)),service='shared-profiles/35.0')
        processes=[];pg=None;database_result=None
        with ExitStack() as stack:
            pglog=stack.enter_context((logs/'postgres.log').open('xb'))
            try:
                atomic_control(RUNTIME/'active-launcher.json',state)
                print('Starting V35 with opt-in C12. Logs:',logs,flush=True)
                pg=start_database(args.db_port,pglog,timeout=args.db_startup_timeout,cancelled=lambda:stop_requested(identifier))
                if stop_requested(identifier):return
                legacy.previous.initialize_database(args.db_port)
                for mode in ('web','worker','corrections','tables'):
                    log=stack.enter_context((logs/(mode+'.log')).open('xb'))
                    processes.append(subprocess.Popen([sys.executable,str(ROOT/'scripts/run_profiles_v35.py'),
                        '--port',str(args.port),'--component',mode],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=FLAGS))
                url=f'http://127.0.0.1:{args.port}'
                headers={'Authorization':'Bearer '+os.environ['CAD_SERVICE_TOKEN']} if os.environ.get('CAD_SERVICE_TOKEN') else {}
                deadline=time.monotonic()+40
                while time.monotonic()<deadline:
                    if stop_requested(identifier):return
                    if any(p.poll() is not None for p in processes):raise RuntimeError('A V35 service component stopped; inspect logs')
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url+'/health',headers=headers),timeout=2) as response:
                            if response.status==200:break
                    except OSError:time.sleep(.2)
                else:raise RuntimeError('HTTP service did not become ready')
                state['status']='running';atomic_control(RUNTIME/'active-launcher.json',state)
                print('Ready:',url,flush=True)
                if args.open:
                    import webbrowser
                    webbrowser.open(url)
                while not stop_requested(identifier):
                    if any(p.poll() is not None for p in processes) or pg is not None and pg.poll() is not None:
                        raise RuntimeError('A V35 service process stopped; inspect logs')
                    time.sleep(.5)
            except KeyboardInterrupt as error:database_result=getattr(error,'database_shutdown',None)
            except Exception as error:
                database_result=getattr(error,'database_shutdown',None);raise
            finally:
                for process in reversed(processes):stop_child(process)
                state['database_stop']=database_result or stop_owned_database(pg,pglog)
                state['status']='stopped';atomic_control(RUNTIME/'active-launcher.json',state)
                print('Service stopped. Documents retained. Database:',state['database_stop']['outcome'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group();actions.add_argument('--check',action='store_true');actions.add_argument('--stop',action='store_true')
    parser.add_argument('--port',type=int,default=8000);parser.add_argument('--db-port',type=int,default=55445)
    parser.add_argument('--db-startup-timeout',type=int,default=300);parser.add_argument('--open',action='store_true')
    parser.add_argument('--component',choices=('web','worker','corrections','tables'),help=argparse.SUPPRESS)
    args=parser.parse_args();os.chdir(ROOT)
    if not 1<=args.port<=65535 or not 1<=args.db_port<=65535:parser.error('Ports must be in1..65535')
    if not 10<=args.db_startup_timeout<=1800:parser.error('Startup timeout must be10..1800 seconds')
    if args.component:component(args.component,args.port)
    elif args.stop:legacy.previous.request_stop()
    else:run(args)
