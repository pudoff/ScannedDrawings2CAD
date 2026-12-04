"""V36 process ownership and isolated bootstrap, without services or production DB."""
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
from types import ModuleType, SimpleNamespace
import sys

import pytest

from cad_recovery import unified_service_entry_v1 as launch


@pytest.fixture
def root(tmp_path):
    target = tmp_path/'Package With Spaces'
    target.mkdir()
    return target


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for name in ('CAD_SERVICE_DSN', 'CAD_SERVICE_STORAGE', 'CAD_SERVICE_LAUNCHER_ROOT',
                 'CAD_SERVICE_LAUNCHER_ID', 'CAD_SERVICE_TIMEOUT_SECONDS', 'CAD_DEMO_OCR_MODELS'):
        monkeypatch.delenv(name, raising=False)
    # Functions intentionally set these; keep mutations local to each test.
    monkeypatch.setattr(launch.os, 'environ', dict(launch.os.environ))


def arguments(**overrides):
    return SimpleNamespace(**(dict(check=False, open=False, port=18036, db_port=55449,
                                  db_startup_timeout=300) | overrides))


def module(monkeypatch, name, **attributes):
    value = ModuleType(name)
    value.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, value)
    return value


def test_bootstrap_excludes_foreign_checkout_and_site_packages(root, monkeypatch):
    for name in launch.PATHS:
        (root/name).mkdir(parents=True, exist_ok=True)
    base = Path(sys.base_prefix).resolve()
    monkeypatch.setattr(sys, 'path', [str(root/'src'), 'foreign-checkout/src', '',
                                   str(base/'Lib/site-packages'), str(base/'Lib'), str(base/'DLLs')])
    monkeypatch.setattr(sys, 'dont_write_bytecode', False)
    monkeypatch.setenv('PYTHONPATH', 'foreign-checkout/src')
    monkeypatch.setenv('PYTHONHOME', 'foreign-interpreter')
    launch.bootstrap_paths(root)
    assert sys.path == [str(root/name) for name in launch.PATHS]+[str(base/'Lib'), str(base/'DLLs')]
    assert 'PYTHONPATH' not in launch.os.environ and 'PYTHONHOME' not in launch.os.environ
    assert sys.dont_write_bytecode is True


def test_missing_runtime_rejects_before_importing_service(root):
    with pytest.raises(RuntimeError, match='runtime is missing'):
        launch.bootstrap_paths(root)


def test_defaults_preserve_original_database_and_documents(root):
    assert launch.configure_environment(root, 55445) is True
    assert launch.os.environ['CAD_SERVICE_DSN'] == 'postgresql://cad_demo@127.0.0.1:55445/cad_recovery_profiles_v1'
    assert Path(launch.os.environ['CAD_SERVICE_STORAGE']) == root/'artifacts/profile-service-v1/storage'
    assert launch.control_root(root) == root/'artifacts/demo-runtime-v1'


def test_explicit_smoke_settings_are_retained(root, monkeypatch):
    monkeypatch.setenv('CAD_SERVICE_DSN', 'postgresql://fixture@127.0.0.1:59000/isolated')
    monkeypatch.setenv('CAD_SERVICE_STORAGE', str(root/'artifacts/smoke/storage'))
    monkeypatch.setenv('CAD_SERVICE_LAUNCHER_ROOT', str(root/'artifacts/smoke/control'))
    monkeypatch.setenv('CAD_SERVICE_TIMEOUT_SECONDS', '1234')
    assert launch.configure_environment(root, 55445) is False
    assert launch.os.environ['CAD_SERVICE_DSN'].endswith(':59000/isolated')
    assert Path(launch.os.environ['CAD_SERVICE_STORAGE']) == root/'artifacts/smoke/storage'
    assert launch.os.environ['CAD_SERVICE_TIMEOUT_SECONDS'] == '1234'
    assert launch.control_root(root) == root/'artifacts/smoke/control'


def test_unified_evidence_budget_keeps_other_worker_guards(root, monkeypatch):
    from cad_recovery.service_profiles_v2.config import Settings
    monkeypatch.setenv('CAD_SERVICE_DSN', 'postgresql://fixture@127.0.0.1:59000/isolated')
    monkeypatch.setenv('CAD_SERVICE_STORAGE', str(root/'artifacts/storage'))
    legacy = Settings.environment()
    unified = launch.settings_from_environment()
    assert legacy.max_output_bytes == 512*1024**2
    assert unified.max_output_bytes == 2*1024**3
    assert unified.max_output_files == legacy.max_output_files == 8000
    assert unified.timeout_seconds == legacy.timeout_seconds == 900
    assert unified.lease_seconds == 90
    assert unified.max_attempts == legacy.max_attempts


def test_relative_storage_resolves_once_and_model_root_cannot_leak(root, monkeypatch):
    monkeypatch.setenv('CAD_SERVICE_STORAGE', 'artifacts/smoke/storage')
    monkeypatch.setenv('CAD_DEMO_OCR_MODELS', 'foreign-checkout/models')
    launch.configure_environment(root, 55445)
    assert Path(launch.os.environ['CAD_SERVICE_STORAGE']) == root/'artifacts/smoke/storage'
    assert Path(launch.os.environ['CAD_DEMO_OCR_MODELS']) == root/'artifacts/models/ppocr-v5'


@pytest.mark.parametrize('value', ['../outside', 'src/control', 'artifacts', 'artifacts/models/control',
    'artifacts/service-runtime-v1/deps/control', 'artifacts/cv-skeleton-runtime-v1/deps/control',
    'artifacts/service-postgres-v1/pgsql/control'])
def test_control_location_cannot_modify_code_or_binary_runtime(root, value):
    with pytest.raises(ValueError):
        launch.control_root(root, {'CAD_SERVICE_LAUNCHER_ROOT': value})


def test_check_requires_only_runtime_verifier_and_has_no_service_side_effects(root, monkeypatch, capsys):
    called = []
    monkeypatch.setattr(launch, 'bootstrap_paths', lambda p: called.append(('bootstrap', p)))
    monkeypatch.setattr(launch, 'verify', lambda p: called.append(('verify', p)) or {'numerical': 'frozen'})
    monkeypatch.setattr(launch, 'configure_environment', lambda *a: pytest.fail('check must not configure a DSN'))
    monkeypatch.setattr(launch, 'initialize', lambda *a, **k: pytest.fail('check must not initialize a database'))
    monkeypatch.setattr(launch.subprocess, 'Popen', lambda *a, **k: pytest.fail('check must not start components'))
    launch.main(['--check'], root=root)
    assert called == [('bootstrap', root), ('verify', root)]
    assert not list(root.iterdir())
    proof = json.loads(capsys.readouterr().out)
    assert proof['services_started'] is False and proof['runtime'] == {'numerical': 'frozen'}


def test_stop_does_not_depend_on_valid_models_or_runtime(root, monkeypatch):
    received = []
    monkeypatch.setattr(launch, 'verify', lambda *a: pytest.fail('stop must not run runtime verification'))
    monkeypatch.setattr(launch, 'bootstrap_paths', lambda *a: pytest.fail('stop must not require dependencies'))
    monkeypatch.setattr(launch, 'request_stop', lambda p: received.append(p))
    launch.main(['--stop'], root=root)
    assert received == [root/'artifacts/demo-runtime-v1']


def test_stop_request_is_token_scoped_and_never_uses_process_kill(root, monkeypatch):
    control = root/'artifacts/control'
    token = 'a'*32
    state = dict(schema_version='demo-launcher/1.0', id=token, status='running')
    launch.atomic_control(control, control/'active-launcher.json', state)
    calls = iter([state, {**state, 'status': 'stopped'}])
    monkeypatch.setattr(launch, 'read_active', lambda path: next(calls))
    monkeypatch.setattr(launch.subprocess, 'run', lambda *a, **k: pytest.fail('stop must not signal PIDs'))
    launch.request_stop(control)
    assert launch.stop_requested(control, token) is True
    assert launch.stop_requested(control, 'b'*32) is False


def test_changed_launcher_is_not_stopped(root, monkeypatch):
    state = dict(schema_version='demo-launcher/1.0', id='a'*32, status='running')
    calls = iter([state, {**state, 'id': 'b'*32}])
    monkeypatch.setattr(launch, 'read_active', lambda path: next(calls))
    with pytest.raises(RuntimeError, match='identity changed'):
        launch.request_stop(root/'artifacts/control')
    assert not launch.stop_path(root/'artifacts/control', 'b'*32).exists()


def test_second_supervisor_cannot_acquire_recorded_launcher_lock(root):
    control = root/'artifacts/control'
    with launch.launcher_lock(control):
        with pytest.raises(RuntimeError, match='already active'):
            with launch.launcher_lock(control):
                pytest.fail('must not acquire another supervisor lock')
    with launch.launcher_lock(control):
        pass  # The OS lock is released normally, not a stale PID file.


def supervisor_mocks(root, monkeypatch, *, external=True, fail_component=None):
    control = root/'artifacts/isolated-control'
    if external:
        monkeypatch.setenv('CAD_SERVICE_DSN', 'postgresql://fixture@127.0.0.1:59000/isolated')
    settings = SimpleNamespace(token=None)
    calls = []
    monkeypatch.setattr(launch, 'verify', lambda p: {'verified': True})
    monkeypatch.setattr(launch, 'settings_from_environment', lambda: settings)
    monkeypatch.setattr(launch, 'launcher_lock', lambda p: nullcontext())
    monkeypatch.setattr(launch, 'available_port', lambda p: calls.append(('port', p)))
    monkeypatch.setattr(launch, 'initialize', lambda s, **k: calls.append(('initialize', s, k)))
    def popen(command, **kwargs):
        name = command[-1]
        calls.append(('spawn', name, command, kwargs))
        if name == fail_component:
            raise OSError('component startup failed')
        return SimpleNamespace(mode=name, poll=lambda: None)
    monkeypatch.setattr(launch.subprocess, 'Popen', popen)
    monkeypatch.setattr(launch, 'spawn_component', lambda command, **k: popen(command,
        cwd=k['root'], stdout=k['log'], stderr=launch.subprocess.STDOUT,
        creationflags=launch.FLAGS, env=dict(launch.os.environ)))
    monkeypatch.setattr(launch, 'stop_child', lambda p: calls.append(('stop', p.mode)))
    monkeypatch.setattr(launch.urllib.request, 'urlopen', lambda *a, **k: nullcontext(SimpleNamespace(status=200)))
    # One poll after initialization, one during readiness, then exit monitor.
    states = iter([False, False, True])
    monkeypatch.setattr(launch, 'stop_requested', lambda *a: next(states))
    return control, settings, calls


def test_external_database_is_never_started_or_stopped_and_children_share_settings(root, monkeypatch):
    control, settings, calls = supervisor_mocks(root, monkeypatch)
    monkeypatch.setattr(launch, 'database_helpers', lambda p: pytest.fail('external PostgreSQL must not be managed'))
    launch.run(arguments(), root, control)
    spawned = [row for row in calls if row[0] == 'spawn']
    assert [row[1] for row in spawned] == ['web', 'worker', 'trainer']
    assert [(row[1], row[2]['managed']) for row in calls if row[0] == 'initialize'] == [(settings, False)]
    for _, _, command, kwargs in spawned:
        assert command[1:4] == ['-I', '-S', '-B']
        assert kwargs['env']['CAD_SERVICE_DSN'].endswith(':59000/isolated')
        assert kwargs['env']['CAD_SERVICE_STORAGE'] == str(root/'artifacts/profile-service-v1/storage')
        assert kwargs['env']['CAD_SERVICE_LAUNCHER_ROOT'] == str(control)
    assert [row[1] for row in calls if row[0] == 'stop'] == ['trainer', 'worker', 'web']
    state = launch.read_active(control)
    assert state['status'] == 'stopped' and state['database_stop']['outcome'] == 'external_not_stopped'


def test_partial_startup_stops_only_children_already_owned(root, monkeypatch):
    control, _, calls = supervisor_mocks(root, monkeypatch, fail_component='worker')
    monkeypatch.setattr(launch, 'database_helpers', lambda p: pytest.fail('external PostgreSQL must not be managed'))
    with pytest.raises(OSError, match='component startup failed'):
        launch.run(arguments(), root, control)
    assert [row[1] for row in calls if row[0] == 'stop'] == ['web']
    assert launch.read_active(control)['status'] == 'stopped'


def test_managed_database_uses_recovery_helper_and_owned_shutdown(root, monkeypatch):
    control, _, calls = supervisor_mocks(root, monkeypatch, external=False)
    postgres = SimpleNamespace(poll=lambda: None)
    def start(port, log, **kwargs):
        calls.append(('start_db', port, kwargs['timeout']))
        return postgres
    def stop(process, log):
        assert process is postgres
        calls.append(('stop_db',))
        return {'outcome': 'stopped'}
    monkeypatch.setattr(launch, 'database_helpers', lambda p: SimpleNamespace(start_database=start, stop_owned_database=stop))
    launch.run(arguments(), root, control)
    assert ('start_db', 55449, 300) in calls and calls[-1] == ('stop_db',)
    assert launch.read_active(control)['database_mode'] == 'managed'


def test_runtime_failure_prevents_all_mutations_and_services(root, monkeypatch):
    def failed(path):
        raise ValueError('runtime changed')
    monkeypatch.setattr(launch, 'verify', failed)
    monkeypatch.setattr(launch, 'configure_environment', lambda *a: pytest.fail('invalid runtime must stop early'))
    with pytest.raises(ValueError, match='runtime changed'):
        launch.run(arguments(), root, root/'artifacts/control')
    assert not list(root.iterdir())


def test_worker_uses_unified_process_and_owner_stop_callback(root, monkeypatch):
    settings = object()
    sentinel = lambda configured: None
    called = []
    monkeypatch.setattr(launch, 'verify', lambda p: {})
    monkeypatch.setattr(launch, 'settings_from_environment', lambda: settings)
    monkeypatch.setenv('CAD_SERVICE_LAUNCHER_ID', 'a'*32)
    module(monkeypatch, 'cad_recovery.service_unified_v1.worker', process_once=sentinel)
    module(monkeypatch, 'cad_recovery.cad_editor_service_geometry_v1',
           install=lambda: pytest.fail('editor decoder changes must not enter the numerical worker'))
    module(monkeypatch, 'cad_recovery.correction_loop_v1', run=lambda s, **k: called.append((s, k)))
    control = root/'artifacts/control'
    launch.component('worker', 18036, root, control)
    assert called[0][0] is settings and called[0][1]['process'] is sentinel
    assert called[0][1]['stopped']() is False
    launch.atomic_control(control, launch.stop_path(control, 'a'*32), {'id': 'a'*32, 'action': 'stop'})
    assert called[0][1]['stopped']() is True


def test_trainer_uses_same_unified_queue_and_upload_storage(root, monkeypatch):
    settings = object()
    queue, files = object(), object()
    observed = []
    store = SimpleNamespace(initialize=lambda: observed.append('initialize'))
    monkeypatch.setattr(launch, 'verify', lambda p: {})
    monkeypatch.setattr(launch, 'settings_from_environment', lambda: settings)
    module(monkeypatch, 'cad_recovery.service_unified_v1.queue', Queue=lambda s: observed.append(('queue', s)) or queue)
    module(monkeypatch, 'cad_recovery.web_c12_upload_v1', Storage=lambda s: observed.append(('storage', s)) or files)
    module(monkeypatch, 'cad_recovery.cad_editor_service_geometry_v1', install=lambda: observed.append('decoder_adapter'))
    module(monkeypatch, 'cad_recovery.cad_editor_store_v1', EditorStore=lambda q: observed.append(('store', q)) or store)
    module(monkeypatch, 'cad_recovery.cad_editor_learning_v1', process_once=lambda st, fs: observed.append(('train', st, fs)))
    module(monkeypatch, 'cad_recovery.correction_loop_v1', run=lambda s, **k: k['process'](s))
    launch.component('trainer', 18036, root, root/'artifacts/control')
    assert observed == ['decoder_adapter', ('queue', settings), ('storage', settings), ('store', queue), 'initialize', ('train', store, files)]


def test_start_wrapper_runs_isolated_with_clean_python_environment(monkeypatch):
    path = Path(__file__).resolve().parents[1]/'scripts/start_profiles_v36.py'
    spec = importlib.util.spec_from_file_location('test_v36_start', path)
    start = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(start)
    monkeypatch.setenv('PYTHONPATH', 'foreign')
    monkeypatch.setenv('PYTHONHOME', 'foreign')
    calls = []
    monkeypatch.setattr(start.subprocess, 'call', lambda command, **kwargs: calls.append((command, kwargs)) or 0)
    assert start.main(['--check']) == 0
    command, kwargs = calls[0]
    assert command[1:4] == ['-I', '-S', '-B'] and command[-1] == '--check'
    assert 'PYTHONPATH' not in kwargs['env'] and 'PYTHONHOME' not in kwargs['env']


@pytest.mark.parametrize('entrypoint', ['run_profiles_v36.py', 'start_profiles_v36.py'])
def test_real_nonisolated_cli_with_spaces_preserves_arguments_and_exit(root, entrypoint):
    """Use actual Python subprocesses, not a mock of CRT/Windows argv parsing."""
    checkout = Path(__file__).resolve().parents[1]
    for name in launch.PATHS:
        (root/name).mkdir(parents=True, exist_ok=True)
    for name in ('run_profiles_v36.py', 'start_profiles_v36.py'):
        (root/'scripts'/name).write_bytes((checkout/'scripts'/name).read_bytes())
    package = root/'src/cad_recovery'
    package.mkdir()
    (package/'__init__.py').write_text('', encoding='utf-8')
    (package/'unified_service_entry_v1.py').write_text(
        "import json,os,sys,time\n"
        "def main(arguments, *, root):\n"
        "    time.sleep(.05)\n"
        "    proof=dict(arguments=arguments,root=str(root),cwd=os.getcwd(),\n"
        "               isolated=sys.flags.isolated,no_site=sys.flags.no_site,\n"
        "               no_bytecode=sys.flags.dont_write_bytecode,\n"
        "               pythonpath=os.environ.get('PYTHONPATH'))\n"
        "    (root/'child-completed.json').write_text(json.dumps(proof),encoding='utf-8')\n"
        "    print('isolated child completed',flush=True)\n"
        "    return 17\n", encoding='utf-8')
    args = ['argument with spaces', 'diameter ⌀20 / R5']
    environment = dict(os.environ, PYTHONPATH='unavailable foreign checkout')
    environment.pop('PYTHONHOME', None)
    completed = subprocess.run([sys.executable, '-B', str(root/'scripts'/entrypoint), *args],
                               cwd=root.parent, env=environment, capture_output=True,
                               text=True, encoding='utf-8', timeout=60)
    assert completed.returncode == 17, completed.stdout+completed.stderr
    assert 'isolated child completed' in completed.stdout
    proof = json.loads((root/'child-completed.json').read_text('utf-8'))
    assert proof['arguments'] == args and Path(proof['root']) == Path(proof['cwd']) == root
    assert proof['isolated'] == proof['no_site'] == proof['no_bytecode'] == 1
    assert proof['pythonpath'] is None


def test_closed_component_gate_prevents_work_and_rejects_another_owner(root, monkeypatch):
    control = root/'artifacts/control'
    token = 'a'*32
    gate = launch.component_gate(control, token, 'worker')
    monkeypatch.setenv('CAD_SERVICE_COMPONENT_GATE', str(gate))
    monkeypatch.setenv('CAD_SERVICE_LAUNCHER_ID', token)
    with pytest.raises(RuntimeError, match='ownership was not established'):
        launch.wait_component_gate(control, 'worker', timeout=.03)
    launch.atomic_control(control, gate, dict(schema_version='unified-component-ownership/1.0',
                                             id='b'*32, component='worker'))
    with pytest.raises(ValueError, match='identity differs'):
        launch.wait_component_gate(control, 'worker')


def test_component_main_waits_for_ownership_before_runtime_or_database(root, monkeypatch):
    calls = []
    monkeypatch.setattr(launch, 'bootstrap_paths', lambda p: calls.append('paths'))
    def gate(control, mode):
        calls.append('gate')
        raise RuntimeError('ownership unavailable')
    monkeypatch.setattr(launch, 'wait_component_gate', gate)
    monkeypatch.setattr(launch, 'component', lambda *args: pytest.fail('must not start service work without ownership'))
    with pytest.raises(RuntimeError, match='ownership unavailable'):
        launch.main(['--component', 'worker'], root=root)
    assert calls == ['paths', 'gate']


def windows_handles(pids):
    """Retain OS identities before termination; never kill by a reused PID."""
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    api.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)]*4)]
    result = []
    try:
        for pid in pids:
            handle = api.OpenProcess(0x100001 | 0x1000, False, pid)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            result.append(dict(pid=pid, handle=handle))
            stamps = [wintypes.FILETIME() for _ in range(4)]
            if not api.GetProcessTimes(handle, *[ctypes.byref(stamp) for stamp in stamps]):
                raise ctypes.WinError(ctypes.get_last_error())
            result[-1]['creation_100ns'] = stamps[0].dwLowDateTime+(stamps[0].dwHighDateTime << 32)
        return api, result
    except BaseException:
        for item in result:
            api.CloseHandle(item['handle'])
        raise


@pytest.mark.parametrize('nested_guard,root_exits_first', [(True, False), (False, True)])
def test_real_windows_component_job_stops_owned_descendants_and_keeps_unrelated(root, nested_guard, root_exits_first):
    if os.name != 'nt':
        pytest.skip('The supplied runtime and Job Object ownership are Windows-specific')
    checkout = Path(__file__).resolve().parents[1]
    control = root/'artifacts/control'
    script = root/'nested process fixture.py'
    script.write_text(
        "import json,os,subprocess,sys,time\nfrom pathlib import Path\n"
        "folder=Path(sys.argv[2]);stage=sys.argv[1]\n"
        "if stage=='leaf':\n"
        "    (folder/'leaf-ready.json').write_text(json.dumps({'pid':os.getpid()}))\n"
        "else:\n"
        "    if stage=='component':\n"
        f"        sys.path.insert(0,{str(checkout/'src')!r})\n"
        "        from cad_recovery.unified_service_entry_v1 import wait_component_gate\n"
        "        wait_component_gate(Path(os.environ['CAD_SERVICE_LAUNCHER_ROOT']),'worker')\n"
        "    child=subprocess.Popen([sys.executable,'-I','-S','-B',__file__,\n"
        "        'nested' if stage=='component' else 'leaf',str(folder),sys.argv[3]])\n"
        "    if stage=='component' and sys.argv[3]=='guard':\n"
        "        from cad_recovery.service_v1.process import ChildGuard\n"
        "        attempt_guard=ChildGuard(child)\n"
        "    (folder/(stage+'-ready.json')).write_text(json.dumps({'pid':os.getpid(),'child':child.pid}))\n"
        "time.sleep(30)\n", encoding='utf-8')
    component_process = unrelated = None
    handles = []
    api = None
    try:
        unrelated = subprocess.Popen([sys.executable, '-I', '-S', '-B', '-c', 'import time;time.sleep(30)'],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with (root/'component.log').open('wb') as log:
            command = [sys.executable, '-I', '-S', '-B', str(script), 'component', str(root),
                       'guard' if nested_guard else 'unguarded']
            component_process = launch.spawn_component(command, root=root, control=control,
                identifier='a'*32, mode='worker', log=log)
            deadline = time.monotonic()+15
            ready = [root/(name+'-ready.json') for name in ('component', 'nested', 'leaf')]
            while not all(path.exists() and path.stat().st_size for path in ready):
                assert component_process.poll() is None, (root/'component.log').read_text('utf-8')
                assert time.monotonic() < deadline, 'Fixture descendants did not start'
                time.sleep(.02)
            identities = [json.loads(path.read_text('utf-8')) for path in ready]
            api, handles = windows_handles([item['pid'] for item in identities])
            assert all(api.WaitForSingleObject(item['handle'], 0) == 258 for item in handles)
            if root_exits_first:
                component_process.terminate()
                component_process.wait(timeout=5)
            launch.stop_child(component_process)
            assert all(api.WaitForSingleObject(item['handle'], 5000) == 0 for item in handles)
            assert unrelated.poll() is None
            (root/'ownership-proof.json').write_text(json.dumps(dict(
                nested_attempt_job=nested_guard, component_root_exited_first=root_exits_first,
                identities=[{k:v for k,v in item.items() if k!='handle'} for item in handles],
                all_owned_exited=True, unrelated_retained=True)), encoding='utf-8')
    finally:
        if component_process is not None:
            launch.stop_child(component_process)
        if api:
            for item in handles:
                if api.WaitForSingleObject(item['handle'], 0) == 258:
                    api.TerminateProcess(item['handle'], 1)
                    api.WaitForSingleObject(item['handle'], 5000)
                api.CloseHandle(item['handle'])
        if unrelated is not None:
            launch.stop_child(unrelated)


def test_failed_job_assignment_keeps_gate_closed_and_reaps_waiting_child(root, monkeypatch):
    from cad_recovery.service_v1 import process as ownership
    real_popen = subprocess.Popen
    started = []
    def tracked(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        started.append(process)
        return process
    monkeypatch.setattr(launch.subprocess, 'Popen', tracked)
    def refused(process):
        raise OSError('Job assignment denied')
    monkeypatch.setattr(ownership, 'ChildGuard', refused)
    control = root/'artifacts/control'
    command = [sys.executable, '-I', '-S', '-B', '-c', 'import time;time.sleep(30)']
    with (root/'waiting.log').open('wb') as log:
        with pytest.raises(OSError, match='Job assignment denied'):
            launch.spawn_component(command, root=root, control=control, identifier='a'*32, mode='worker', log=log)
    assert len(started) == 1 and started[0].poll() is not None
    assert not launch.component_gate(control, 'a'*32, 'worker').exists()
