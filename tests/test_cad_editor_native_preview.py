"""R6/R7: editor previews use the same native geometry as save/reopen."""
from contextlib import nullcontext
from types import SimpleNamespace
from uuid import uuid4

import ezdxf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cad_recovery import cad_editor_api_v1 as api
from cad_recovery import cad_editor_geometry_v1 as cad


def fixture_dxf():
    doc = ezdxf.new('R2010', setup=True)
    cad.dimension(doc.modelspace(), dict(kind='linear', a=[0, 0], b=[100, 0], position=[0, 30],
                  text='100', text_height=10, arrow_size=7), {})
    doc.modelspace().add_spline(fit_points=[(0, -30), (40, -10), (100, -30)])
    return cad.write_dxf(doc)


def memory_api(monkeypatch, raw=None):
    """Real routes/geometry, in-memory store only: no PostgreSQL or user documents."""
    raw = raw or fixture_dxf()
    context = dict(job_id=str(uuid4()), version=1, page=0, manifest_sha='a'*64,
                   original_dxf=dict(sha256=api.digest(raw)), raster=dict(id='source'),
                   render_box=[-20, -50, 120, 70], dxf_to_source=None, raster_size=None)
    rows = {}

    class Store:
        initialize = lambda self: None
        model = lambda self, db: None
        lock_page = lambda self, *args: None

        def latest(self, *args):
            return next(reversed(rows.values()), None)

        def revision(self, db, job, version, page, revision, **kwargs):
            return rows[str(revision)]

        def create(self, db, job, version, page, revision, request_sha, metadata, data):
            rows[str(revision)] = dict(id=str(revision), request_sha=request_sha, metadata=metadata, dxf=data)

    store = Store()
    monkeypatch.setattr(api, 'EditorStore', lambda queue: store)
    monkeypatch.setattr(api, 'source_context', lambda *args: context)
    monkeypatch.setattr(api, 'verified', lambda *args, **kwargs: raw)
    app = FastAPI()
    api.install(app, SimpleNamespace(token=None), dict(queue=SimpleNamespace(connect=lambda: nullcontext(None)),
                                                     storage=object()))
    route = api.BASE.format(job_id=context['job_id'], version=1, page=0)
    return app, rows, context, route


def payload(context, operations, parent=None):
    return dict(parent=parent, manifest_sha=context['manifest_sha'],
                base_dxf_sha=context['original_dxf']['sha256'], operations=operations)


@pytest.mark.parametrize('kind', ['linear', 'aligned', 'radius', 'diameter', 'angular',
                                  'arc_length', 'ordinate_x', 'ordinate_y'])
def test_preview_matches_native_dimension_save_for_each_kind(kind):
    doc = ezdxf.new('R2010', setup=True)
    props = dict(kind=kind, a=[0, 0], b=[100, 0], c=[0, 100], position=[50, 30],
                 text='<>', text_height=10, arrow_size=7)
    cad.dimension(doc.modelspace(), props, {})
    raw = cad.write_dxf(doc)
    original = cad.describe(doc)['entities'][0]
    ops = [dict(op='update', id=original['id'], props=dict(text='Проверено <>', position=[60, 35]))]
    preview = cad.preview_operations(cad.read_dxf(raw), ops)
    saved, *_ = cad.apply(cad.read_dxf(raw), ops)
    [reopened] = cad.describe(cad.read_dxf(saved))['entities']
    assert preview == [dict(id=original['id'], paths=reopened['paths'])]
    assert preview[0]['paths'] and any('text' in path for path in preview[0]['paths'])


def test_regression_r6_center_attachment_and_r7_true_spline():
    raw = fixture_dxf()
    dim, spline = cad.describe(cad.read_dxf(raw))['entities']
    vertices = [[0, -30], [40, 5], [100, -30]]
    ops = [dict(op='update', id=dim['id'], props={'text': '100*'}),
           dict(op='update', id=spline['id'], props=dict(vertices=vertices))]
    previews = {row['id']: row['paths'] for row in cad.preview_operations(cad.read_dxf(raw), ops)}
    text = next(path for path in previews[dim['id']] if 'text' in path)
    assert text['attachment'] == 5 and text['top'] is True
    assert text['at'] == pytest.approx([50, 35.1]) and text['text'] == '100*'
    points = previews[spline['id']][0]['points']
    assert len(points) > len(vertices) and points != vertices
    saved, *_ = cad.apply(cad.read_dxf(raw), ops)
    [curve] = cad.read_dxf(saved).modelspace().query('SPLINE')
    assert points == cad.paths(curve, cad.fields(curve))[0]['points']


def test_client_ids_survive_new_and_linked_dimension_recreation():
    ops = [dict(op='add', type='DIMENSION', client_id='new-2', props=dict(kind='linear',
                a=[0, 0], b=[50, 0], position=[0, 30], text='<>', source='new-1')),
           dict(op='add', type='LINE', client_id='new-1', props=dict(start=[0, 0], end=[100, 0])),
           dict(op='add', type='SPLINE', client_id='new-3', props=dict(vertices=[[0, 0], [20, 10], [50, 0]]))]
    preview = cad.preview_operations(ezdxf.new('R2010'), ops)
    assert {row['id'] for row in preview} == {'new-2', 'new-3'}
    assert next(p['text'] for row in preview if row['id'] == 'new-2' for p in row['paths'] if 'text' in p) == '100'
    raw, *_ = cad.apply(ezdxf.new('R2010'), ops)
    doc = cad.read_dxf(raw)
    [source] = doc.modelspace().query('LINE')
    [dimension] = doc.modelspace().query('DIMENSION')
    updates = [dict(op='update', id=source.dxf.handle, props={'end': [120, 0]})]
    result = cad.preview_operations(cad.read_dxf(raw), updates)
    dim = next(row for row in result if row['id'] == dimension.dxf.handle)
    assert next(p['text'] for p in dim['paths'] if 'text' in p) == '120'


def test_preview_route_is_read_only_and_matches_commit_reopen(monkeypatch):
    app, rows, context, route = memory_api(monkeypatch)
    with TestClient(app, client=('127.0.0.1', 50000)) as client:
        before = client.get(route).json()
        dim = before['entities'][0]
        data = payload(context, [dict(op='update', id=dim['id'], props={'text': '100*'})])
        for _ in range(2):
            preview = client.post(route+'/preview', json=data)
            assert preview.status_code == 200 and 'no-store' in preview.headers['cache-control']
            assert rows == {} and client.get(route).json() == before
        saved = client.put(route, json=dict(data, id=str(uuid4()), reviewed=False))
        assert saved.status_code == 200 and len(rows) == 1
        reopened = client.get(route).json()
        [dim] = [row for row in reopened['entities'] if row['type'] == 'DIMENSION']
        preview_dim = next(row for row in preview.json()['entities'] if row['id'] == before['entities'][0]['id'])
        assert preview_dim['paths'] == dim['paths']
        assert client.post(route+'/preview', json=data).status_code == 409
        data['parent'] = saved.json()['revision_id']
        data['operations'] = []
        assert client.post(route+'/preview', json=data).status_code == 200 and len(rows) == 1


@pytest.mark.parametrize('change,code', [({'base_dxf_sha': 'wrong'}, 409), ({'manifest_sha': 'wrong'}, 409),
    ({'extra': True}, 422), ({'operations': 'invalid'}, 422),
    ({'operations': [dict(op='add', type='SPLINE', props=dict(vertices=[[0, 0]]))]}, 422)])
def test_preview_rejects_stale_or_invalid_requests(monkeypatch, change, code):
    app, rows, context, route = memory_api(monkeypatch)
    with TestClient(app, client=('127.0.0.1', 50000)) as client:
        response = client.post(route+'/preview', json=payload(context, []) | change)
        assert response.status_code == code and not rows
        assert client.post(route+'/preview', json=payload(context, []), headers={'origin': 'https://other.invalid'}).status_code == 403
        assert client.post(route+'/preview', content='{}', headers={'content-type': 'text/plain'}).status_code == 415


def test_preview_remote_access_body_limit_and_numeric_limits(monkeypatch):
    app, rows, context, route = memory_api(monkeypatch)
    with TestClient(app, client=('192.0.2.1', 50000)) as client:
        assert client.post(route+'/preview', json=payload(context, [])).status_code == 403
    with TestClient(app, client=('127.0.0.1', 50000)) as client:
        invalid = payload(context, [dict(op='add', type='SPLINE', props=dict(vertices=[[0, 0], [1, 2], [3, 0]]))])
        import json
        data = json.dumps(invalid).replace('[1, 2]', '[NaN, 2]')
        assert client.post(route+'/preview', content=data, headers={'content-type': 'application/json'}).status_code == 422
        monkeypatch.setattr(api, 'BODY_LIMIT', 8)
        assert client.post(route+'/preview', json=payload(context, [])).status_code == 413
    assert not rows
