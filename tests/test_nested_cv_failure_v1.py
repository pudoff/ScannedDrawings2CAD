"""Only a current, fully correlated terminal source failure reaches the Web."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4
import subprocess

import pytest
from fastapi.testclient import TestClient

from cad_recovery import nested_cv_failure_v1 as bridge
from cad_recovery import unified_service_pipeline_v1 as pipeline
from cad_recovery.child_lifecycle_v1 import child_main
from cad_recovery.runtime_progress_v4 import Progress
from cad_recovery.worker_contract_v1 import WorkerIdentity, PUBLIC_CODES
from cad_recovery.service_unified_v1 import api, worker
from cad_recovery.runtime_worker_v3 import BudgetError
from test_unified_service_api_v1 import service, historical_result


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def identity():
    return WorkerIdentity(**{name: str(uuid4()) for name in
        ('request_id', 'job_id', 'run_id', 'attempt_id')}, version=1).record()


def child_receipts(state):
    storage = state.numerical / 'output/private/c12-baseline'
    child_identity = identity()
    child = storage / 'attempts' / child_identity['attempt_id']
    child.mkdir(parents=True)
    request = dict(source=str(state.source), input_sha256=bridge.digest(state.source),
        output=str(child / 'output'), _artifact_storage=str(storage),
        _worker_identity=child_identity, profile_binding=state.c12,
        options={**state.numerical_request['options'], 'profile': state.c12['name']})
    diagnostic = dict(schema_version='cv-source-failure/1.0', code=bridge.CODE,
        stage='source_graph', reason='skeleton_pixel_budget', counters={'pixels': 132480},
        identity=child_identity, input_sha256=request['input_sha256'],
        intake_succeeded=True, conversion_completed=False)
    context = dict(schema_version='worker-failure/1.0', identity=child_identity,
                   stage='child', code=bridge.CODE, error_type='SourcePathsIncomplete')
    write(child / 'request.json', request)
    write(child / 'cv-source-failure.json', diagnostic)
    write(child / 'child-context-error.json', context)
    for name in ('status.json', 'child-failure.json'):
        write(child / name, {'ok': False, 'code': bridge.CODE})
    state.child, state.diagnostic = child, diagnostic
    return child


@pytest.fixture
def state(tmp_path, monkeypatch):
    root = tmp_path / 'runtime'
    storage = root / 'artifacts/storage'
    storage.mkdir(parents=True)
    source = storage / 'source.png'
    source.write_bytes(b'current uploaded source')
    owner = identity()
    folder = storage / 'attempts' / owner['run_id'] / owner['attempt_id']
    folder.mkdir(parents=True)
    c12 = dict(name='native_cad_layers_draft', schema_version='processing-profile/dch/12.0', sha256='c'*64)
    binding = dict(name='native_cad_defense_draft', schema_version='unified-cad/6.0',
                   sha256='d'*64, numerical_base_profile_sha256=c12['sha256'])
    options = dict(profile=binding['name'], render_dpi=120., image_dpi=None, rotation_deg=0)
    request = dict(source=str(source), input_sha256=bridge.digest(source),
        output=str(folder / 'output'), options=options, profile_binding=binding,
        _worker_identity=owner, _artifact_storage=str(storage))
    numerical = folder / 'numerical'
    numerical_request = dict(source=str(source), output=str(numerical / 'output'),
                             options=options, profile_binding=binding)
    value = SimpleNamespace(root=root, folder=folder, source=source, numerical=numerical,
        request=request, numerical_request=numerical_request, c12=c12, binding=binding)
    monkeypatch.setattr(bridge, 'numerical_binding', lambda root: deepcopy(c12))
    monkeypatch.setattr(bridge, 'verify_retained', Mock(return_value=(root / 'retained',
        dict(original_C12_sha256=c12['sha256'], full=True))))
    return value


def populate(state):
    write(state.numerical / 'request.json', state.numerical_request)
    child_receipts(state)


def read(state):
    return bridge.verified_nested_cv_failure(state.root, state.numerical,
                                             state.request, state.numerical_request)


@pytest.mark.parametrize('schema,name', [
    ('unified-cad/4.0', 'native_cad_unified_draft'),
    ('unified-cad/5.0', 'native_cad_compact_draft'),
    ('unified-cad/6.0', 'native_cad_defense_draft')])
def test_current_correlated_terminal_failure_for_all_retained_profiles(state, schema, name):
    state.binding.update(schema_version=schema, name=name)
    state.request['options']['profile'] = name
    populate(state)
    error = read(state)
    assert isinstance(error, bridge.SourcePathsIncomplete)
    assert error.code == bridge.CODE and error.diagnostic == state.diagnostic
    bridge.verify_retained.assert_called_once_with(state.root, full=True)


def change(path, mutate):
    value = json.loads(path.read_text('utf-8'))
    mutate(value)
    write(path, value)


@pytest.mark.parametrize('fault', [
    'missing_status', 'missing_child_failure', 'missing_context', 'missing_diagnostic',
    'second_attempt', 'wrong_directory', 'changed_source', 'foreign_source',
    'foreign_outer_attempt', 'foreign_child_identity', 'foreign_context_identity',
    'foreign_diagnostic_identity', 'wrong_source_sha', 'wrong_child_sha',
    'wrong_profile', 'wrong_ancestor', 'wrong_options', 'wrong_child_output',
    'wrong_child_storage', 'wrong_numerical_request', 'wrong_numerical_output',
    'success_status', 'conflicting_terminal', 'untyped_context', 'unknown_reason',
    'wrong_stage', 'intake_false', 'completed_true', 'bad_counter', 'unknown_counter',
    'success_child_seal', 'success_numerical_receipt', 'runtime_changed',
    'duplicate_json_key', 'oversized_diagnostic', 'hardlinked_diagnostic', 'old_schema'])
def test_missing_foreign_ambiguous_or_tampered_receipt_never_promoted(state, fault):
    populate(state)
    child = state.child
    targets = {'missing_status': 'status.json', 'missing_child_failure': 'child-failure.json',
               'missing_context': 'child-context-error.json', 'missing_diagnostic': 'cv-source-failure.json'}
    if fault in targets:
        (child / targets[fault]).unlink()
    elif fault == 'second_attempt': (child.parent / str(uuid4())).mkdir()
    elif fault == 'wrong_directory': child.rename(child.with_name(str(uuid4())))
    elif fault == 'changed_source': state.source.write_bytes(b'changed source')
    elif fault == 'foreign_source':
        foreign = state.source.with_name('foreign.png'); foreign.write_bytes(state.source.read_bytes())
        change(child / 'request.json', lambda x: x.update(source=str(foreign)))
    elif fault == 'foreign_outer_attempt': state.request['_worker_identity']['attempt_id'] = str(uuid4())
    elif fault in ('foreign_child_identity', 'foreign_context_identity', 'foreign_diagnostic_identity'):
        target = {'foreign_child_identity': ('request.json', '_worker_identity'),
                  'foreign_context_identity': ('child-context-error.json', 'identity'),
                  'foreign_diagnostic_identity': ('cv-source-failure.json', 'identity')}[fault]
        change(child / target[0], lambda x: x[target[1]].update(attempt_id=str(uuid4())))
    elif fault == 'wrong_source_sha': change(child / 'cv-source-failure.json', lambda x: x.update(input_sha256='0'*64))
    elif fault == 'wrong_child_sha': change(child / 'request.json', lambda x: x.update(input_sha256='0'*64))
    elif fault == 'wrong_profile': change(child / 'request.json', lambda x: x['profile_binding'].update(sha256='0'*64))
    elif fault == 'wrong_ancestor': state.binding['numerical_base_profile_sha256'] = '0'*64
    elif fault == 'wrong_options': change(child / 'request.json', lambda x: x['options'].update(rotation_deg=90))
    elif fault == 'wrong_child_output': change(child / 'request.json', lambda x: x.update(output=str(child.parent / 'output')))
    elif fault == 'wrong_child_storage': change(child / 'request.json', lambda x: x.update(_artifact_storage=str(child.parent)))
    elif fault == 'wrong_numerical_request': change(state.numerical / 'request.json', lambda x: x['options'].update(rotation_deg=90))
    elif fault == 'wrong_numerical_output': state.numerical_request['output'] = str(state.folder / 'output')
    elif fault == 'success_status': write(child / 'status.json', {'ok': True})
    elif fault == 'conflicting_terminal': write(child / 'child-failure.json', {'ok': False, 'code': 'processing_timeout'})
    elif fault == 'untyped_context': change(child / 'child-context-error.json', lambda x: x.update(error_type='RuntimeError'))
    elif fault == 'unknown_reason': change(child / 'cv-source-failure.json', lambda x: x.update(reason='unrelated_failure'))
    elif fault == 'wrong_stage': change(child / 'cv-source-failure.json', lambda x: x.update(stage='publication'))
    elif fault == 'intake_false': change(child / 'cv-source-failure.json', lambda x: x.update(intake_succeeded=False))
    elif fault == 'completed_true': change(child / 'cv-source-failure.json', lambda x: x.update(conversion_completed=True))
    elif fault == 'bad_counter': change(child / 'cv-source-failure.json', lambda x: x['counters'].update(pixels=True))
    elif fault == 'unknown_counter': change(child / 'cv-source-failure.json', lambda x: x['counters'].update(unknown=1))
    elif fault == 'success_child_seal': write(child / 'sealed-result.json', {})
    elif fault == 'success_numerical_receipt': write(state.numerical / 'unified-result.json', {})
    elif fault == 'runtime_changed': bridge.verify_retained.side_effect = ValueError('changed retained bytes')
    elif fault == 'duplicate_json_key':
        (child / 'status.json').write_text('{"ok":true,"ok":false,"code":"cv_paths_incomplete"}')
    elif fault == 'oversized_diagnostic': (child / 'cv-source-failure.json').write_bytes(b' ' * 65537)
    elif fault == 'hardlinked_diagnostic': os.link(child / 'cv-source-failure.json', state.folder / 'foreign-receipt.json')
    elif fault == 'old_schema': state.binding['schema_version'] = 'unified-cad/2.0'
    assert read(state) is None


def test_linked_receipt_is_not_followed(state, monkeypatch):
    populate(state)
    original = Path.is_symlink
    target = state.child / 'cv-source-failure.json'
    monkeypatch.setattr(Path, 'is_symlink', lambda path: path == target or original(path))
    assert read(state) is None


def prepare_adapter(state, monkeypatch, *, cause=None):
    monkeypatch.setattr(pipeline, 'ROOT', state.root)
    monkeypatch.setattr(pipeline, 'validate_binding', lambda name, value: state.binding)
    monkeypatch.setattr(pipeline, 'verify', Mock(return_value=dict(runtime_index_sha256='e'*64)))
    def failed(argv, **kwargs):
        state.numerical_request = json.loads(Path(argv[-1]).read_text('utf-8'))
        child_receipts(state)
        if cause:
            for name in ('status.json', 'child-failure.json'):
                write(state.child / name, {'ok': False, 'code': cause})
        raise subprocess.CalledProcessError(1, argv)
    monkeypatch.setattr(pipeline.subprocess, 'run', failed)


def test_service_lifecycle_propagates_current_error_without_publishing_output(state, monkeypatch):
    prepare_adapter(state, monkeypatch)
    path = state.folder / 'request.json'
    write(path, state.request)
    with pytest.raises(bridge.SourcePathsIncomplete): child_main(path, pipeline.execute)
    status = json.loads((state.folder / 'status.json').read_text('utf-8'))
    context = json.loads((state.folder / 'child-context-error.json').read_text('utf-8'))
    assert status == {'ok': False, 'code': bridge.CODE}
    assert context['identity'] == state.request['_worker_identity']
    assert not (state.folder / 'output').exists()
    assert not (state.folder / 'sealed-result.json').exists()
    assert pipeline.verify.call_count == 2


@pytest.mark.parametrize('cause', ['processing_timeout', 'memory_limit', 'lease_lost_or_cancelled', 'input_integrity', 'processing_failed'])
def test_stale_cv_evidence_cannot_override_a_different_terminal_cause(state, monkeypatch, cause):
    prepare_adapter(state, monkeypatch, cause=cause)
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.execute(state.request, Progress(state.folder / 'progress.json'))


def test_changed_outer_runtime_cannot_upgrade_failure(state, monkeypatch):
    prepare_adapter(state, monkeypatch)
    pipeline.verify.side_effect = [dict(runtime_index_sha256='e'*64), dict(runtime_index_sha256='f'*64)]
    with pytest.raises(ValueError, match='runtime changed'):
        pipeline.execute(state.request, Progress(state.folder / 'progress.json'))


@pytest.mark.parametrize('error', [BudgetError('memory_limit'), BudgetError('processing_timeout'),
                                 subprocess.TimeoutExpired(['numerical'], 1)])
def test_budget_or_timeout_exception_never_enters_receipt_reader(state, monkeypatch, error):
    prepare_adapter(state, monkeypatch)
    monkeypatch.setattr(pipeline.subprocess, 'run', Mock(side_effect=error))
    probe = Mock(side_effect=AssertionError('Reader must not run'))
    monkeypatch.setattr(bridge, 'verified_nested_cv_failure', probe)
    with pytest.raises(type(error)):
        pipeline.execute(state.request, Progress(state.folder / 'progress.json'))
    probe.assert_not_called()


def test_worker_whitelist_extends_only_the_explicit_cv_code():
    for code in PUBLIC_CODES | {bridge.CODE}:
        assert worker.public_failure_code(BudgetError(code)) == code
    assert worker.public_failure_code(BudgetError('untrusted_error')) == 'processing_failed'
    assert worker.public_failure_code(RuntimeError('cv_paths_incomplete')) == 'processing_failed'


@pytest.mark.parametrize('returncode', [-9, -15, 2, 137, 143])
def test_non_exception_exit_never_reads_an_earlier_cv_receipt(state, monkeypatch, returncode):
    prepare_adapter(state, monkeypatch)
    monkeypatch.setattr(pipeline.subprocess, 'run',
                        Mock(side_effect=subprocess.CalledProcessError(returncode, ['numerical'])))
    probe = Mock(side_effect=AssertionError('Reader must not run'))
    monkeypatch.setattr(bridge, 'verified_nested_cv_failure', probe)
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.execute(state.request, Progress(state.folder / 'progress.json'))
    probe.assert_not_called()


@pytest.mark.parametrize('code', [bridge.CODE, 'memory_limit', 'processing_timeout', 'lease_lost_or_cancelled'])
def test_worker_publishes_only_the_preserved_public_code(state, monkeypatch, code):
    owner = state.request['_worker_identity']
    run = dict(id=owner['run_id'], owner=owner['attempt_id'], job_id=owner['job_id'], version=1,
        input_path='source.png', input_sha256=state.request['input_sha256'],
        options={**state.request['options'], '_profile_binding': state.binding})
    queue = SimpleNamespace(bind_storage=Mock(), claim=Mock(return_value=run),
        heartbeat=Mock(return_value=True), finish=Mock(return_value=True), close_heartbeat=Mock())
    files = SimpleNamespace(root=state.source.parent, path=lambda name: state.source,
                            attempt=lambda run: state.folder)
    monkeypatch.setattr(worker, 'validate_binding', lambda name, binding: binding)
    monkeypatch.setattr(worker, 'reap_dead_attempts', lambda *args: None)
    def keeper(heartbeat, seconds, report):
        return SimpleNamespace(start=lambda: report({'owned': True}), stop=Mock(), alive=lambda: True)
    monkeypatch.setattr(worker, 'LeaseKeeper', keeper)
    monkeypatch.setattr(worker, 'execute_attempt', Mock(side_effect=BudgetError(code)))
    assert worker.process_once(SimpleNamespace(lease_seconds=90), queue=queue, storage=files)
    if code == 'lease_lost_or_cancelled':
        queue.finish.assert_not_called()
    else:
        assert queue.finish.call_args.kwargs['error']['code'] == code
        assert set(queue.finish.call_args.kwargs) == {'error'}
    queue.close_heartbeat.assert_called_once_with(run)


def test_public_diagnostics_exposes_stored_cv_code_without_reclassifying_history(service):
    job, _, _ = historical_result(service)
    run = service.queue.run(job, 1)
    with TestClient(api.create_web_app(service.settings, **service.dependencies),
                    headers=service.headers) as client:
        run.update(status='failed', error={'code': bridge.CODE})
        current = client.get(f'/v1/jobs/{job}/versions/1/worker-error')
        assert current.status_code == 200 and current.json()['code'] == bridge.CODE
        assert current.json()['recovered'] is False
        run['error']['code'] = 'processing_failed'
        old = client.get(f'/v1/jobs/{job}/versions/1/worker-error')
        assert old.status_code == 200 and old.json().get('code') != bridge.CODE


def test_actual_generated_javascript_renders_only_typed_cv_as_complex_geometry_failure():
    executable = os.environ.get('CAD_TEST_NODE') or shutil.which('node')
    if not executable:
        candidate = Path.home() / 'AppData/Local/Programs/Microsoft VS Code/Code.exe'
        if candidate.is_file(): executable = str(candidate)
    if not executable: pytest.skip('Node/V8 is required for actual JavaScript behaviour')
    bundle = api.check_assets()
    selector = re.search(r'<select id="profile">(.*?)</select>', bundle['index.html'], re.S)[1]
    profiles = [dict(value=match[1], label=match[3]) for match in
                re.finditer(r'<option value="([^"]+)"([^>]*)>(.*?)</option>', selector, re.S)]
    payload = dict(javascript=bundle['app.js'], profiles=profiles,
        defaultProfile=re.search(r'<option value="([^"]+)" selected>', selector)[1],
        initialNote=re.search(r'<p id="unified-profile-note"[^>]*>(.*?)</p>', bundle['index.html'], re.S)[1])
    from cad_recovery.cv_failure_diagnostics_v1 import MESSAGE, WARNING
    payload.update(cvMessage=MESSAGE, cvWarning=WARNING)
    # Reuse the existing DOM/network boundary harness, exposing the actual
    # renderer as well; no error-selection implementation is copied here.
    harness = Path(__file__).with_name('unified_profile_hint.cjs').read_text('utf-8')
    old = 'globalThis.testUI = {state, options, renderUnifiedState, refreshJob}'
    assert harness.count(old) == 1
    harness = harness.replace(old, old[:-1] + ', renderState}')
    anchor = '  process.stdout.write(JSON.stringify('
    assert harness.count(anchor) == 1
    harness = harness.replace(anchor, '''  for (const code of ['cv_paths_incomplete', 'processing_failed', 'memory_limit', 'processing_timeout', 'user_cancelled', 'unknown']) {
    ui.state.job = {versions:[{version:7, status:'failed', options:{}, error:{code}}]};
    ui.state.version = 7; ui.renderState();
    const text = element('result-description').textContent;
    assert.equal(text === input.cvMessage, code === 'cv_paths_incomplete', code);
    assert.equal(element('quality-message').textContent === input.cvWarning, code === 'cv_paths_incomplete', code);
    assert.equal(element('download-dxf').disabled, true, 'Failed run cannot download partial CAD');
    cases.push('failure-message:' + code);
  }
''' + anchor)
    result = subprocess.run([executable, '-e', harness], input=json.dumps(payload),
        text=True, encoding='utf-8', capture_output=True, timeout=20,
        env={**os.environ, 'ELECTRON_RUN_AS_NODE': '1'})
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    assert len(json.loads(result.stdout)['cases']) == 25
