"""Presentation transport contracts without a PostgreSQL fixture dependency."""
from dataclasses import replace
from io import BytesIO
import asyncio
import json
from pathlib import Path
from uuid import uuid4

import pytest
pytest.importorskip('fastapi')
from fastapi.testclient import TestClient
from PIL import Image

from cad_recovery.service_demo_v1.api import create_app
from cad_recovery.service_demo_v1.config import ProcessingOptions, Settings
from cad_recovery.service_demo_v1.worker import process_once
from cad_recovery.service_v1.storage import Storage


class QueueDouble:
    def __init__(self, run=None):
        self.pending = run
        self.options = None
        self.finished = None

    def ping(self):
        return True

    def create(self, record, options):
        self.options = options
        return {'version': 1, 'status': 'queued'}

    def new_version(self, job, options):
        self.options = options
        return {'version': 2, 'status': 'queued'}

    def claim(self):
        result, self.pending = self.pending, None
        return result

    def heartbeat(self, run):
        return True

    def finish(self, run, **kwargs):
        self.finished = kwargs
        return True


def source_png():
    stream = BytesIO()
    Image.new('RGB', (40, 30), 'white').save(stream, format='PNG')
    return stream.getvalue()


@pytest.fixture
def settings(tmp_path):
    return Settings(tmp_path/'storage', 'postgresql://unused', timeout_seconds=15)


@pytest.mark.parametrize('profile', [None, 'presentation_draft', 'baseline', 'geometry_observations'])
def test_upload_preserves_explicit_profile_and_defaults_to_presentation(settings, profile):
    queue = QueueDouble()
    with TestClient(create_app(settings, queue=queue)) as client:
        params = {'filename': 'drawing.png'}
        if profile is not None:
            params['profile'] = profile
        response = client.post('/v1/jobs', params=params, content=source_png(), headers={'Content-Type': 'image/png'})
    assert response.status_code == 202
    assert queue.options['profile'] == (profile or 'presentation_draft')
    assert len(list(settings.root.glob('inputs/*/source.png'))) == 1


def test_invalid_profile_is_rejected_before_persisting_input(settings):
    with TestClient(create_app(settings, queue=QueueDouble())) as client:
        response = client.post('/v1/jobs?filename=x.png&profile=pretend_verified', content=source_png(), headers={'Content-Type': 'image/png'})
    assert response.status_code == 422
    assert not list(settings.root.glob('inputs/*'))


def test_new_version_accepts_presentation_and_rejects_client_model_paths(settings):
    queue = QueueDouble()
    with TestClient(create_app(settings, queue=queue)) as client:
        path = f'/v1/jobs/{uuid4()}/versions'
        assert client.post(path, json={'profile': 'presentation_draft'}).status_code == 202
        assert queue.options['profile'] == 'presentation_draft'
        assert client.post(path, json={'profile': 'presentation_draft', 'ocr_models': 'untrusted'}).status_code == 422


def test_environment_timeout_is_explicit(monkeypatch, tmp_path):
    monkeypatch.setenv('CAD_SERVICE_DSN', 'postgresql://unused')
    monkeypatch.setenv('CAD_SERVICE_STORAGE', str(tmp_path))
    monkeypatch.setenv('CAD_SERVICE_TIMEOUT_SECONDS', '600')
    assert Settings.environment().timeout_seconds == 600
    monkeypatch.setenv('CAD_SERVICE_TIMEOUT_SECONDS', '-1')
    with pytest.raises(ValueError):
        Settings.environment()


def worker_case(settings, tmp_path, *, oversized=False):
    storage = Storage(settings)
    async def chunks():
        yield source_png()
    record = asyncio.run(storage.upload('drawing.png', chunks()))
    run = {**record, 'id': str(uuid4()), 'owner': str(uuid4()), 'options': ProcessingOptions().model_dump()}
    queue = QueueDouble(run)
    script = tmp_path/'controlled_child.py'
    demo = {'mode': 'raster_ink_draft', 'modelspace_counts': {'SOLID': 2}, 'geometry_entity_count': 2,
            'empty': False, 'units': 'source_pixels', 'physical_geometry_approved': False,
            'preview_rendered_from_dxf': True}
    report = {'status': 'needs_review', 'page_count': 1, 'pages': [
        {'page_index': 0, 'status': 'needs_review', 'issues': [], 'demo_export': demo}], 'limitations': ['draft']}
    script.write_text("import json,sys\nfrom pathlib import Path\n"
                      "r=json.loads(Path(sys.argv[2]).read_text());p=Path(r['output']);p.mkdir()\n"
                      f"(p/'report.json').write_text({json.dumps(json.dumps(report))})\n"
                      + ("(p.parent/'oversized-cache.bin').write_bytes(b'x'*200000)\n" if oversized else ''), encoding='utf-8')
    process_once(settings, queue=queue, storage=storage, runner=script)
    return queue, storage, demo


def test_worker_retains_export_metadata_in_published_summary(settings, tmp_path):
    queue, storage, demo = worker_case(settings, tmp_path)
    assert 'error' not in queue.finished
    assert queue.finished['summary']['pages'][0]['demo_export'] == demo
    manifest = json.loads(storage.path(queue.finished['manifest']['path']).read_text())
    assert manifest['summary']['pages'][0]['demo_export'] == demo
    assert manifest['summary']['status'] == 'needs_review'


def test_fast_child_cannot_publish_after_exceeding_attempt_budget(settings, tmp_path):
    queue, _, _ = worker_case(replace(settings, max_output_bytes=10000), tmp_path, oversized=True)
    assert queue.finished['error']['code'] == 'output_limit'
    assert 'manifest' not in queue.finished
