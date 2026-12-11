"""M5 HTTP/UI integration using real routing, seals and native editor geometry."""
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace
from uuid import uuid4

import ezdxf
import pytest
from fastapi.testclient import TestClient

from cad_recovery import cad_editor_api_v1 as editor
from cad_recovery import cad_editor_geometry_v1 as geometry
from cad_recovery.service_v1.config import Settings
from cad_recovery.service_unified_v1 import api
from cad_recovery.web_c12_upload_v1 import Storage


CURRENT = dict(name=api.NAME, schema_version='unified-cad/1.0', sha256='c'*64)
COMPACT = dict(name='native_cad_compact_draft', schema_version='unified-cad/3.0', sha256='d'*64)
DEFENSE = dict(name='native_cad_defense_draft', schema_version='unified-cad/6.0', sha256='e'*64)
CATALOG = {row['name']:row for row in (CURRENT, COMPACT, DEFENSE)}
OLD = dict(name='historical_unknown', schema_version='processing-profile/12.0', sha256='a'*64,
           label='Сохранённый старый профиль')


class MemoryQueue:
    def __init__(self):
        self.documents, self.runs, self.created, self.cancelled = {}, {}, [], []

    def bind_storage(self):
        pass

    def ping(self):
        return True

    def connect(self):
        return nullcontext(None)

    def create(self, record, options):
        self.documents[str(record['id'])] = dict(record, created_at='2026-12-04T00:00:00Z')
        self.created.append((deepcopy(record), deepcopy(options)))
        return self.new_version(record['id'], options)

    def new_version(self, job_id, options):
        job = str(job_id)
        if job not in self.documents:
            raise KeyError(job)
        number = 1 + max((v for j, v in self.runs if j == job), default=0)
        row = dict(id=str(uuid4()), job_id=job, version=number, status='queued', attempts=0,
                   options={**options, '_profile_binding': deepcopy(CATALOG[options['profile']])}, summary=None, error=None,
                   created_at='2026-12-04T00:00:00Z', started_at=None, finished_at=None)
        self.runs[job, number] = row
        return row

    def job(self, job_id):
        job = str(job_id)
        return self.documents[job], [r for (j, _), r in self.runs.items() if j == job]

    def run(self, job_id, version):
        return self.runs[str(job_id), version]

    def cancel(self, job_id, version):
        row = self.run(job_id, version)
        self.cancelled.append((str(job_id), version))
        if row['status'] in ('queued', 'running'):
            row.update(status='failed', error={'code': 'user_cancelled'})
        return row


@pytest.fixture
def service(tmp_path, monkeypatch):
    settings = Settings(tmp_path/'storage', 'postgresql://not-used', token='test-secret')
    queue, storage = MemoryQueue(), Storage(settings)
    store = SimpleNamespace(initializations=0, queue=None, latest=lambda *args: None,
                            model=lambda *args: None)

    def initialize():
        store.initializations += 1

    store.initialize = initialize

    def editor_store(repo):
        assert repo is queue
        store.queue = repo
        return store

    monkeypatch.setattr(editor, 'EditorStore', editor_store)
    monkeypatch.setattr(api, 'resolve_profile', lambda name=api.NAME: deepcopy(CATALOG[name]))
    deps = dict(queue=queue, storage=storage, reviews=SimpleNamespace(list=lambda *args: []),
                correction_store=object(), table_store=object())
    return SimpleNamespace(settings=settings, queue=queue, storage=storage, store=store,
                           dependencies=deps, headers={'Authorization': 'Bearer test-secret'})


def historical_result(service, profile=OLD):
    queue, files = service.queue, service.storage
    job = str(uuid4())
    source_sha = sha256(b'original').hexdigest()
    queue.documents[job] = dict(id=job, original_name='old.png', input_sha256=source_sha,
                                size_bytes=8, created_at='2026-12-03T00:00:00Z')
    options = dict(profile=profile['name'], render_dpi=120., image_dpi=None, rotation_deg=0)
    summary = dict(status='needs_review', page_count=1, processing_profile=deepcopy(profile), pages=[])
    report = dict(schema_version='test-report/1.0', source_sha256=source_sha,
                  processing_options=options, **summary)
    folder = files.root/'attempts'/str(uuid4())/str(uuid4())
    output = folder/'output'
    output.mkdir(parents=True)
    (output/'report.json').write_text(json.dumps(report), encoding='utf-8')
    doc = ezdxf.new('R2010')
    doc.modelspace().add_line((0, 0), (10, 10))
    doc.saveas(output/'page-001.dxf')
    manifest = files.seal(folder, summary)
    row = dict(id=str(uuid4()), job_id=job, version=1, status='completed', attempts=1,
               options={**options, '_profile_binding': deepcopy(profile)}, summary=summary, error=None,
               manifest=manifest, created_at='2026-12-03T00:00:00Z', started_at=None, finished_at=None)
    queue.runs[job, 1] = row
    return job, output, deepcopy(row)


def test_real_web_mount_initializes_editor_once_and_keeps_viewer_and_upload_assets(service):
    web = api.create_web_app(service.settings, **service.dependencies)
    underlying = next(r.app for r in web.routes if getattr(r, 'path', None) == '')
    assert underlying.state.unified_dependencies['storage'] is service.storage
    assert underlying.state.unified_dependencies['queue'] is service.queue
    assert service.store.initializations == 0
    editor_get = [r for r in underlying.routes if getattr(r, 'path', None) == editor.BASE and 'GET' in r.methods]
    assert len(editor_get) == 1
    with TestClient(web, headers=service.headers) as client:
        assert service.store.initializations == 1
        html = client.get('/').text
        javascript = client.get('/demo/assets/app.js').text
        assert f'<option value="{api.NAME}" selected>{api.LABEL}</option>' in html
        selector = html.split('<select id="profile">')[1].split('</select>')[0]
        assert selector.count('<option') == 3
        assert f'<option value="{COMPACT["name"]}">' in selector
        assert f'<option value="{DEFENSE["name"]}">' in selector
        assert 'id="cad-editor"' in html and 'id="cancel-processing"' in html
        assert 'Повторная обработка таблиц здесь недоступна' in html
        assert 'e.dataTransfer.files[0]' in javascript and "$('file-input').addEventListener('change'" in javascript
        assert "$('profile').value = o.profile;" not in javascript
        assert 'binding?.sha256' in javascript and 'r.options?.profile' in javascript
        assert javascript.count('const cadEditor = createCadEditor(') == 1
        assert 'completedSerial' in javascript and 'previewSerial' in javascript
        assert 'state.version === version && state.jobEpoch === epoch' in javascript
        inspector = client.get('/demo/assets/inspector.js').text
        assert inspector == api.check_assets()['inspector.js']
        assert client.get('/demo/assets/cad-editor.js').status_code == 200
        assert client.get('/demo/assets/cad-editor.js?body=altered&name=test.css').content == client.get('/demo/assets/cad-editor.js').content
        assert client.get('/demo/assets/cad-editor-shapes.js').status_code == 200
        assert client.get('/demo/assets/' + geometry.TEXT_FONT).content[:4] == b'\x00\x01\x00\x00'
    assert service.store.initializations == 1


def test_only_unified_can_be_submitted_old_history_is_not_relabelled(service):
    job, output, old = historical_result(service)
    before = {p.name: sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}
    with TestClient(api.create_api(service.settings, **service.dependencies), headers=service.headers) as client:
        catalog = client.get('/v1/profiles').json()
        assert catalog['default'] == api.NAME and catalog['profiles'] == [CURRENT, COMPACT, DEFENSE]
        assert catalog['labels'][api.NAME] == api.LABEL
        identity = client.get(f'/v1/jobs/{job}/versions/1/result-info').json()
        assert identity['processing_profile'] == OLD and identity['history_kind'] == 'historical_profile_result'
        assert identity['seal_verified'] and identity['read_only']
        assert not identity['new_run_policy']['execution_authorized']
        bundle = client.get(f'/v1/jobs/{job}/versions/1/artifacts').json()
        assert bundle['quality']['processing_profile'] == OLD
        dxf = next(a for a in bundle['artifacts'] if a['filename'] == 'page-001.dxf')
        assert client.get(dxf['download_url']).content == (output/'page-001.dxf').read_bytes()
        for name in (OLD['name'], 'native_cad_layers_draft', 'native_cad_c12_draft'):
            assert client.post(f'/v1/jobs/{job}/versions', json={'profile': name}).status_code == 422
            assert client.post('/v1/jobs', params={'filename': 'input.png', 'profile': name},
                               content=b'\x89PNG\r\n\x1a\n', headers={'Content-Type': 'image/png'}).status_code == 422
        assert client.post(f'/v1/jobs/{job}/versions', json={}).status_code == 202
        assert service.queue.run(job, 2)['options']['profile'] == api.NAME
        assert client.get(f'/v1/jobs/{job}').json()['versions'][0]['options'] == old['options']
    assert service.queue.run(job, 1) == old
    assert before == {p.name: sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}


@pytest.mark.parametrize('additional', [COMPACT, DEFENSE])
def test_additional_profile_can_be_requested_without_changing_default_or_history(service, additional):
    job,output,old=historical_result(service)
    with TestClient(api.create_api(service.settings, **service.dependencies),headers=service.headers) as client:
        candidate=client.post(f'/v1/jobs/{job}/versions',json={'profile':additional['name']})
        assert candidate.status_code==202
        row=service.queue.run(job,candidate.json()['version'])
        assert row['options']['profile']==additional['name'] and row['options']['_profile_binding']==additional
        default=client.post(f'/v1/jobs/{job}/versions',json={})
        assert default.status_code==202
        row=service.queue.run(job,default.json()['version'])
        assert row['options']['profile']==api.NAME and row['options']['_profile_binding']==CURRENT
        assert service.queue.run(job,1)==old


@pytest.mark.parametrize('integration_state',['M6_selected_C12','stage4_retained_C12_API_IO_guard'])
def test_service_runtime_reports_contract_identity_without_full_runtime_scan(service, monkeypatch,integration_state):
    calls = []
    contract = dict(service=dict(version='V36', Web_connected=True, integration_state=integration_state),
                    numerical=dict(profile_sha256=CURRENT['sha256']), runtime_version='test-installed-runtime')

    def catalogs(root):
        calls.append(root)
        return dict(index_sha256='e'*64), {}, contract

    monkeypatch.setattr(api, 'load_distribution', catalogs)
    with TestClient(api.create_api(service.settings, **service.dependencies), headers=service.headers) as client:
        assert client.get('/v1/service-runtime', headers={'Authorization': ''}).status_code == 401
        result = client.get('/v1/service-runtime')
        assert result.status_code == 200
        value = result.json()
        assert value['service_version'] == 'V36' and value['service_wired']
        assert value['runtime_index_sha256'] == 'e'*64
        assert value['numerical_profile_sha256'] == CURRENT['sha256']
        assert not value['quality_admitted'] and not value['manual_CAD_verified']
        assert not value['capabilities']['legacy_table_recompute']
        assert not value['capabilities']['legacy_correction_recompute']
        assert value['capabilities']['historical_identity_preserved']
        assert calls == [api.ROOT]
        contract['service']['version'] = 'V35'
        assert client.get('/v1/service-runtime').status_code == 400


def test_tampered_result_is_rejected_by_existing_nested_seal(service):
    job, output, _ = historical_result(service)
    (output/'page-001.dxf').write_bytes(b'tampered')
    with TestClient(api.create_api(service.settings, **service.dependencies), headers=service.headers) as client:
        assert client.get(f'/v1/jobs/{job}/versions/1/artifacts').status_code == 400
        assert client.get(f'/v1/jobs/{job}/versions/1/result-info').status_code == 400


def test_pdf_and_raster_limits_authorization_and_unknown_options(service):
    with TestClient(api.create_api(service.settings, **service.dependencies), headers=service.headers) as client:
        for name, length, expected in [('large.pdf', 51*1024**2, 202),
                                       ('large.pdf', api.PDF_LIMIT + 1, 413),
                                       ('large.png', api.RASTER_LIMIT + 1, 413)]:
            result = client.post('/v1/jobs', params={'filename': name}, content=b'%PDF-1.7\n',
                headers={'Content-Type': 'application/pdf', 'Content-Length': str(length)})
            assert result.status_code == expected
        assert len(service.queue.created) == 1
        assert service.queue.created[0][1]['profile'] == api.NAME
        assert client.post('/v1/jobs', params={'filename': 'x.png'}, content=b'\x89PNG\r\n\x1a\n',
                           headers={'Authorization': 'Bearer wrong', 'Content-Length': str(api.PDF_LIMIT + 1)}).status_code == 401
        assert client.post('/v1/jobs', params={'filename': 'x.png'}, content=b'bad',
                           headers={'Content-Type': 'image/png'}).status_code == 400
        assert client.post('/v1/jobs', params={'filename': 'x.png'}, content=b'bad',
                           headers={'Content-Type': 'text/html'}).status_code == 415


def test_chunked_limit_removes_partial_upload_without_queue_entry(service):
    from dataclasses import replace
    service.dependencies['storage'] = Storage(replace(service.settings, max_upload_bytes=16))
    with TestClient(api.create_api(service.settings, **service.dependencies), headers=service.headers) as client:
        data = (part for part in (b'\x89PNG\r\n\x1a\n', b'123456789'))
        assert client.post('/v1/jobs?filename=x.png', content=data,
                           headers={'Content-Type': 'image/png'}).status_code == 413
    assert not service.queue.created
    assert not list((service.storage.root/'inputs').glob('*'))


def test_cancel_is_scoped_and_terminal_results_unchanged(service):
    job, _, completed = historical_result(service)
    service.queue.new_version(job, {'profile': api.NAME})
    other, _, _ = historical_result(service)
    service.queue.new_version(other, {'profile': api.NAME})
    with TestClient(api.create_api(service.settings, **service.dependencies), headers=service.headers) as client:
        route = f'/v1/jobs/{job}/versions/2/cancel'
        assert client.post(route, headers={'Authorization': ''}).status_code == 401
        assert client.post(route, headers={'Origin': 'https://other.invalid'}).status_code == 403
        result = client.post(route)
        assert result.status_code == 200 and result.json()['error']['code'] == 'user_cancelled'
        assert service.queue.run(other, 2)['status'] == 'queued'
        assert client.post(f'/v1/jobs/{job}/versions/1/cancel').json()['status'] == 'completed'
        assert service.queue.run(job, 1) == completed
        assert client.post(f'/v1/jobs/{uuid4()}/versions/1/cancel').status_code == 404


def test_editor_large_native_preview_uses_same_dependencies_and_actual_lifespan(service, monkeypatch):
    doc = ezdxf.new('R2010')
    doc.modelspace().add_spline(fit_points=[(0, 0), (15, 20), (40, 0)])
    raw = geometry.write_dxf(doc)
    job = str(uuid4())
    context = dict(job_id=job, version=1, page=0, manifest_sha='a'*64,
                   original_dxf=dict(sha256=editor.digest(raw)))
    seen = []

    def source_context(repo, files, *args):
        assert repo is service.queue and files is service.storage
        seen.append(args)
        return context

    monkeypatch.setattr(editor, 'source_context', source_context)
    monkeypatch.setattr(editor, 'verified', lambda *args, **kwargs: raw)
    operations = [dict(op='add', type='TEXT', props=dict(insert=[0, 0], text='A'*100, height=2)) for _ in range(45)]
    spline = geometry.describe(doc)['entities'][0]
    operations.append(dict(op='update', id=spline['id'], props=dict(vertices=[[0, 0], [15, 30], [40, 0]])))
    payload = dict(parent=None, manifest_sha=context['manifest_sha'], base_dxf_sha=editor.digest(raw), operations=operations)
    assert 4096 < len(json.dumps(payload)) < editor.BODY_LIMIT
    with TestClient(api.create_web_app(service.settings, **service.dependencies), headers=service.headers) as client:
        response = client.post(editor.BASE.format(job_id=job, version=1, page=0) + '/preview', json=payload)
        assert response.status_code == 200, response.text
        assert service.store.initializations == 1 and len(seen) == 1
        result = response.json()
        curve = next(row for row in result['entities'] if row['id'] == spline['id'])
        assert len(curve['paths'][0]['points']) > 3
        assert client.post(editor.BASE.format(job_id=job, version=1, page=0) + '/preview', content=b'{}',
                           headers={'Content-Type': 'application/json', 'Content-Length': str(editor.BODY_LIMIT+1)}).status_code == 413


def test_old_refinement_writes_are_explicitly_disabled(service):
    with TestClient(api.create_api(service.settings, **service.dependencies), headers=service.headers) as client:
        for tail in ('tables/preview', 'tables/published/text-preview', 'corrections/preview'):
            result = client.post(f'/v1/jobs/{uuid4()}/versions/1/pages/0/{tail}', json={})
            assert result.status_code == 409 and 'Редактировать чертёж' in result.json()['detail']
    assert not service.queue.created


def test_comparison_child_uses_isolated_paths_and_cleans_up(service, monkeypatch, tmp_path):
    from cad_recovery.service_unified_v1 import comparison
    output = tmp_path/'source'
    output.mkdir()
    dxf = output/'page-001.dxf'
    dxf.write_bytes(b'original CAD')
    (output/'report.json').write_text(json.dumps({'pages': [{}]}), encoding='utf-8')
    calls = []

    class Process:
        def __init__(self, command, **kwargs):
            calls.append((command, kwargs))
            self.output = comparison.Path(command[command.index('--output') + 1])
            self.done = False

        def wait(self, timeout=None):
            self.output.write_text(json.dumps({'dxf_sha256': 'a'*64, 'svg': '<svg/>',
                                               'display_runtime': {'isolated': True}}), encoding='utf-8')
            self.done = True
            return 0

        def poll(self):
            return 0 if self.done else None

        def kill(self):
            self.done = True

    budget = SimpleNamespace(check=lambda: None, measurements=lambda: {'bounded': True}, stop=lambda: None)
    monkeypatch.setattr(comparison.subprocess, 'Popen', Process)
    monkeypatch.setattr(comparison, 'AttemptBudget', lambda *args, **kwargs: budget)
    monkeypatch.setenv('PYTHONPATH', str(tmp_path/'other-package'))
    monkeypatch.setenv('PYTHONHOME', str(tmp_path/'other-python'))
    viewer = comparison.UnifiedComparisons(service.storage)
    try:
        result = viewer._render(dxf, 'a'*64, [0, 0, 10, 10])
        assert result['status'] == 'ready' and result['display_runtime']['isolated']
        command, kwargs = calls[0]
        assert command[1:4] == ['-I', '-S', '-B']
        assert command[4] == str(comparison.ROOT/'scripts/render_unified_comparison_v1.py')
        assert 'PYTHONPATH' not in kwargs['env'] and 'PYTHONHOME' not in kwargs['env']
        assert not list(viewer.work.iterdir()) and dxf.read_bytes() == b'original CAD'
        assert not viewer.children
    finally:
        viewer.close()
