"""Local V36 supervision without changing historical runtime/profile factories.

Managed startup retains the original PostgreSQL cluster and document storage.
An explicitly supplied DSN is externally managed: this launcher never starts or
stops that database. Separate control/storage paths make integration runs local
to their own fixture while retaining the same Queue/Storage for all components.
"""
import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
PATHS = ('artifacts/cv-skeleton-runtime-v1/deps',
         'artifacts/service-runtime-v1/deps', 'runtime/algorithm-deps', 'src', 'scripts')
COMPONENTS = ('web', 'worker', 'trainer')
FLAGS = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
IDENTIFIER = re.compile(r'[0-9a-f]{32}\Z')


def bootstrap_paths(root):
    """Keep the explicit runtime precedence and only CPython stdlib afterwards."""
    root = Path(root).resolve()
    paths = [root/name for name in PATHS]
    if not all(path.is_dir() for path in paths):
        raise RuntimeError('Unified source/service/CV runtime is missing; install its pinned package first.')
    base = Path(sys.base_prefix).resolve()
    standard = []
    for value in sys.path:
        if not value:
            continue
        path = Path(value).resolve()
        if (path.is_relative_to(base) and 'site-packages' not in path.parts
                and 'dist-packages' not in path.parts and str(path) not in standard):
            standard.append(str(path))
    sys.path[:] = [str(path) for path in paths] + standard
    sys.dont_write_bytecode = True
    os.environ.pop('PYTHONPATH', None)
    os.environ.pop('PYTHONHOME', None)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def control_root(root, environment=None):
    environment = os.environ if environment is None else environment
    root = Path(root).resolve()
    raw = Path(environment.get('CAD_SERVICE_LAUNCHER_ROOT', str(root/'artifacts/demo-runtime-v1')))
    raw = raw if raw.is_absolute() else root/raw
    for path in (raw, *raw.parents):
        if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
            raise ValueError('Launcher control directory must not use a linked path.')
    control = raw.resolve()
    if not control.is_relative_to(root/'artifacts') or control == root/'artifacts':
        raise ValueError('Launcher controls must use a subdirectory of this package artifacts.')
    protected = ('artifacts/models', 'artifacts/service-runtime-v1/deps',
                 'artifacts/cv-skeleton-runtime-v1/deps', 'artifacts/service-postgres-v1/pgsql',
                 'artifacts/retained-numerical-v1','artifacts/c12')
    if any(control.is_relative_to(root/name) for name in protected):
        raise ValueError('Launcher controls cannot modify the pinned runtime.')
    return control


def atomic_control(control, path, value):
    control = Path(control).resolve()
    path = Path(path)
    if not path.resolve().is_relative_to(control):
        raise ValueError('Control file escapes its launcher directory.')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_active(control):
    path = control/'active-launcher.json'
    if not path.exists():
        return None
    state = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(state, dict) or state.get('schema_version') != 'demo-launcher/1.0'
            or not isinstance(state.get('id'), str) or not IDENTIFIER.fullmatch(state['id'])
            or state.get('status') not in ('starting', 'running', 'stopped')):
        raise RuntimeError('Invalid recorded launcher state; inspect active-launcher.json.')
    return state


def stop_path(control, identifier):
    if not isinstance(identifier, str) or not IDENTIFIER.fullmatch(identifier):
        raise ValueError('Invalid launcher identifier.')
    return control/'control'/('stop-'+identifier+'.json')


def stop_requested(control, identifier):
    try:
        request = json.loads(stop_path(control, identifier).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return isinstance(request, dict) and request.get('id') == identifier and request.get('action') == 'stop'


def request_stop(control, *, timeout=180):
    state = read_active(control)
    if state is None or state['status'] == 'stopped':
        print('No active launcher is recorded. No process was signalled.')
        return
    identifier = state['id']
    atomic_control(control, stop_path(control, identifier), dict(id=identifier, action='stop'))
    print('Stop requested. Waiting for owned processes and safe database shutdown...', flush=True)
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        current = read_active(control)
        if current is None or current['id'] != identifier:
            raise RuntimeError('Launcher identity changed; no other launcher was stopped.')
        if current['status'] == 'stopped':
            print('Stopped. Documents retained.', flush=True)
            return
        time.sleep(.2)
    raise RuntimeError('Shutdown is not yet acknowledged; inspect logs. No process was forcibly killed.')


@contextmanager
def launcher_lock(control):
    import msvcrt
    control.mkdir(parents=True, exist_ok=True)
    with (control/'launcher.lock').open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError('A launcher is already active. Stop its recorded service before starting V36.') from None
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def available_port(port):
    try:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    except OSError:
        raise RuntimeError(f'Local port {port} is busy.') from None


def stop_child(process):
    guard = getattr(process, '_unified_component_guard', None)
    if guard is not None:
        # A component can exit before its descendants. The still-owned Job
        # handle is authoritative; never discover/kill processes by reused PID.
        guard.close()
        process._unified_component_guard = None
    if process.poll() is not None:
        return
    if guard is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def component_gate(control, identifier, mode):
    if not isinstance(identifier, str) or not IDENTIFIER.fullmatch(identifier) or mode not in COMPONENTS:
        raise ValueError('Invalid component ownership identity.')
    return control/'components'/identifier/(mode+'.json')


def wait_component_gate(control, mode, *, timeout=30):
    """No runtime probe or descendant starts before supervisor Job assignment."""
    supplied = os.environ.get('CAD_SERVICE_COMPONENT_GATE')
    if supplied is None:
        return  # An explicit standalone component has no supervising launcher.
    identifier = os.environ.get('CAD_SERVICE_LAUNCHER_ID')
    gate = component_gate(control, identifier, mode)
    if Path(supplied).resolve() != gate.resolve():
        raise ValueError('Component startup gate belongs to another launcher.')
    expected = dict(schema_version='unified-component-ownership/1.0', id=identifier, component=mode)
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if stop_requested(control, identifier):
            raise RuntimeError('Component startup cancelled.')
        if gate.exists():
            if json.loads(gate.read_text(encoding='utf-8')) != expected:
                raise ValueError('Component startup gate identity differs.')
            return
        time.sleep(.02)
    raise RuntimeError('Component ownership was not established; no service work started.')


def spawn_component(command, *, root, control, identifier, mode, log):
    from cad_recovery.service_v1.process import ChildGuard
    gate = component_gate(control, identifier, mode)
    if gate.exists():
        raise FileExistsError('Component startup gate already exists.')
    environment = dict(os.environ, CAD_SERVICE_COMPONENT_GATE=str(gate),
                       CAD_SERVICE_LAUNCHER_ID=identifier, CAD_SERVICE_LAUNCHER_ROOT=str(control))
    process = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=FLAGS, env=environment)
    try:
        process._unified_component_guard = ChildGuard(process)
        atomic_control(control, gate, dict(schema_version='unified-component-ownership/1.0',
                                           id=identifier, component=mode))
    except BaseException:
        # A failed assignment never releases the waiting component; kill only
        # this retained process handle and any already-created owned Job.
        stop_child(process)
        raise
    return process


def configure_environment(root, db_port):
    """Preserve an explicit DSN/storage; return whether the database is managed."""
    managed = not bool(os.environ.get('CAD_SERVICE_DSN', '').strip())
    if managed:
        os.environ['CAD_SERVICE_DSN'] = f'postgresql://cad_demo@127.0.0.1:{db_port}/cad_recovery_profiles_v1'
    from .unified_release_runtime_v1 import DISTRIBUTION,read_numerical
    retained=(root/DISTRIBUTION).exists() and read_numerical(root)['schema_version']=='unified-cad/4.0'
    if retained:
        from .retained_numerical_runtime_v1 import workspace_artifacts,service_storage
        default_storage=workspace_artifacts(root)/'service/storage'
    else:default_storage=root/'artifacts/profile-service-v1/storage'
    storage = Path(os.environ.get('CAD_SERVICE_STORAGE', str(default_storage)))
    storage=storage if storage.is_absolute() else root/storage
    if retained:storage=service_storage(root,storage)
    os.environ['CAD_SERVICE_STORAGE'] = str(storage.resolve())
    os.environ.setdefault('CAD_SERVICE_TIMEOUT_SECONDS', '900')
    os.environ['CAD_DEMO_OCR_MODELS'] = str(root/'artifacts/models/ppocr-v5')
    os.environ.setdefault('XDG_CACHE_HOME', str(root/'artifacts/.cache'))
    os.environ.update(PYTHONIOENCODING='utf-8', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    return managed


def settings_from_environment():
    from cad_recovery.service_profiles_v2.config import Settings
    # One immutable C12 ancestor, the numerical result and its service copy
    # remain auditable. D01 alone has 355 MiB of baseline evidence: retaining
    # those records exceeds the legacy 512 MiB cap without larger input data.
    return replace(Settings.environment(), lease_seconds=90, max_output_bytes=2*1024**3)


def verify(root):
    from cad_recovery.unified_service_runtime_v1 import verify as verify_runtime
    return verify_runtime(root)


def database_helpers(root):
    # Reuse the qualified recovery/ownership implementation with its original
    # cluster path. No monkeypatch of DATA, schemas, factories or worker globals.
    import profile_database_v2
    bootstrap_paths(root)  # Its historical run_demo import adds sys.path entries.
    return profile_database_v2


def initialize(settings, *, managed, db_port):
    if managed:
        import psycopg
        from psycopg import sql
        with psycopg.connect(host='127.0.0.1', port=db_port, user='cad_demo', dbname='postgres',
                             connect_timeout=2, autocommit=True) as db:
            if not db.execute('SELECT 1 FROM pg_database WHERE datname=%s', ('cad_recovery_profiles_v1',)).fetchone():
                db.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier('cad_recovery_profiles_v1')))
    from cad_recovery.service_unified_v1 import initialize as initialize_service
    initialize_service(settings)


def component(mode, port, root, control):
    verify(root)
    settings = settings_from_environment()
    identifier = os.environ.get('CAD_SERVICE_LAUNCHER_ID')
    stopped = (lambda: stop_requested(control, identifier)) if identifier else (lambda: False)
    if mode == 'web':
        import uvicorn
        from cad_recovery.service_unified_v1.api import create_web_app
        uvicorn.run(create_web_app(settings), host='127.0.0.1', port=port, access_log=False,
                    server_header=False, timeout_keep_alive=5, limit_concurrency=16)
    elif mode == 'worker':
        from cad_recovery.correction_loop_v1 import run
        from cad_recovery.service_unified_v1.worker import process_once
        run(settings, process=process_once, stopped=stopped, label='Unified conversion',
            sleep=lambda seconds: time.sleep(max(2., seconds)))
    elif mode == 'trainer':
        from cad_recovery.correction_loop_v1 import run
        from cad_recovery.service_unified_v1.queue import Queue
        from cad_recovery.web_c12_upload_v1 import Storage
        from cad_recovery.cad_editor_service_geometry_v1 import install
        install()  # V36 editor DXF decoding only; never in the numerical worker.
        from cad_recovery.cad_editor_store_v1 import EditorStore
        from cad_recovery.cad_editor_learning_v1 import process_once
        queue, files = Queue(settings), Storage(settings)
        store = EditorStore(queue)
        store.initialize()
        run(settings, process=lambda configured: process_once(store, files), stopped=stopped,
            label='Reviewed line-role trainer', sleep=lambda seconds: time.sleep(max(10., seconds)))
    else:
        raise ValueError('Unsupported V36 component.')


def run(args, root, control):
    proof = verify(root)
    if args.check:
        print(json.dumps(dict(status='OK', service='V36', services_started=False, runtime=proof), ensure_ascii=True))
        return
    managed = configure_environment(root, args.db_port)
    settings = settings_from_environment()
    if managed and args.port == args.db_port:
        raise ValueError('HTTP and database ports must differ.')
    with launcher_lock(control):
        available_port(args.port)
        logs = control/'logs'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:8])
        logs.mkdir(parents=True)
        identifier = uuid4().hex
        os.environ['CAD_SERVICE_LAUNCHER_ROOT'] = str(control)
        os.environ['CAD_SERVICE_LAUNCHER_ID'] = identifier
        state = dict(schema_version='demo-launcher/1.0', id=identifier, status='starting', pid=os.getpid(),
                     port=args.port, db_port=args.db_port if managed else None, logs=str(logs.relative_to(root)),
                     service='shared-profiles/36.0', database_mode='managed' if managed else 'external')
        processes, database, postgres, database_result = [], None, None, None
        with ExitStack() as stack:
            pglog = stack.enter_context((logs/'postgres.log').open('xb'))
            try:
                atomic_control(control, control/'active-launcher.json', state)
                print('Starting V36 unified service. Logs:', logs, flush=True)
                if managed:
                    database = database_helpers(root)
                    postgres = database.start_database(args.db_port, pglog, timeout=args.db_startup_timeout,
                                                       cancelled=lambda: stop_requested(control, identifier))
                if stop_requested(control, identifier):
                    return
                initialize(settings, managed=managed, db_port=args.db_port)
                for mode in COMPONENTS:
                    log = stack.enter_context((logs/(mode+'.log')).open('xb'))
                    command = [sys.executable, '-I', '-S', '-B', str(root/'scripts/run_profiles_v36.py'),
                               '--port', str(args.port), '--component', mode]
                    processes.append(spawn_component(command, root=root, control=control,
                        identifier=identifier, mode=mode, log=log))
                url = f'http://127.0.0.1:{args.port}'
                headers = {'Authorization': 'Bearer '+settings.token} if settings.token else {}
                deadline = time.monotonic()+60
                while time.monotonic() < deadline:
                    if stop_requested(control, identifier):
                        return
                    if any(process.poll() is not None for process in processes):
                        raise RuntimeError('A V36 component stopped; inspect its log.')
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url+'/health', headers=headers), timeout=2) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        time.sleep(.2)
                else:
                    raise RuntimeError('V36 HTTP service did not become ready.')
                state['status'] = 'running'
                atomic_control(control, control/'active-launcher.json', state)
                print('Ready:', url, flush=True)
                if args.open:
                    import webbrowser
                    webbrowser.open(url)
                while not stop_requested(control, identifier):
                    if (any(process.poll() is not None for process in processes)
                            or postgres is not None and postgres.poll() is not None):
                        raise RuntimeError('A V36 process stopped; inspect logs.')
                    time.sleep(.5)
            except KeyboardInterrupt as error:
                database_result = getattr(error, 'database_shutdown', None)
            except BaseException as error:
                database_result = getattr(error, 'database_shutdown', None)
                raise
            finally:
                for process in reversed(processes):
                    stop_child(process)
                state['database_stop'] = (database_result or database.stop_owned_database(postgres, pglog)) if database else {'outcome': 'external_not_stopped'}
                state['status'] = 'stopped'
                atomic_control(control, control/'active-launcher.json', state)
                print('Service stopped. Documents retained. Database:', state['database_stop']['outcome'], flush=True)


def main(argv=None, *, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--check', action='store_true')
    actions.add_argument('--stop', action='store_true')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--db-port', type=int, default=55445)
    parser.add_argument('--db-startup-timeout', type=int, default=300)
    parser.add_argument('--open', action='store_true')
    parser.add_argument('--component', choices=COMPONENTS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 1 <= args.db_port <= 65535:
        parser.error('Ports must be in 1..65535.')
    if not 10 <= args.db_startup_timeout <= 1800:
        parser.error('Database startup timeout must be in 10..1800 seconds.')
    if args.component and (args.check or args.stop or args.open):
        parser.error('A component cannot be combined with a supervisor action.')
    root = Path(root).resolve()
    control = control_root(root)
    if args.stop:
        request_stop(control)
    else:
        bootstrap_paths(root)
        if args.component:
            wait_component_gate(control, args.component)
            component(args.component, args.port, root, control)
        else:
            run(args, root, control)
