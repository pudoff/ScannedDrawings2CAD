"""HTTP smoke for CAD revisions and optional closed-loop training fixtures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile

import ezdxf
from PIL import Image, ImageDraw

from cad_recovery import cad_editor_geometry_v1 as geometry
from cad_recovery import cad_editor_learning_v1 as learning
from cad_recovery.cad_editor_store_v1 import EditorStore, SCHEMA
from cad_recovery.service_profiles_v10.storage import Storage
from cad_recovery.service_profiles_v2.config import Settings
from cad_recovery.service_profiles_v21.queue import Queue

VOLUME = Path('/app/artifacts/profile-service-v1')
WITNESS = VOLUME / 'cad-editor-smoke-result.json'


def request(url, payload=None, *, status=200):
    headers = {'Content-Type': 'application/json'} if payload is not None else {}
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=body, method='PUT' if payload is not None else 'GET', headers=headers)
    try:
        response = urlopen(req, timeout=75)
    except HTTPError as error:
        response = error
    with response:
        content = response.read()
        assert response.status == status, (req.method, url, response.status, content[:2000])
        return content


def get(url):
    return json.loads(request(url))


def editor_smoke(url, job):
    base = f'{url}/v1/jobs/{job}/versions/1/pages/0/cad-editor'
    page = get(base)
    baseline = next(e for e in page['entities'] if e['type'] == 'LINE' and not page['layers'][e['layer']]['off'])
    extra = dict(op='add', type='DIMENSION', attrs={'layer': 'DIMENSIONS_DRAFT'},
                 props=dict(kind='radius', a=[120, 80], b=[135, 80], position=[145, 100], text='<>'))
    edits = [
        dict(op='update', id=baseline['id'], attrs={'layer': 'AXES_CV', 'linetype': 'CENTER', 'lineweight': 13}),
        dict(op='add', type='ARC', attrs={'layer': 'CAD_HIDDEN', 'linetype': 'DASHED'},
             props=dict(center=[100,100], radius=12, start_angle=20, end_angle=175)),
        dict(op='add', type='TEXT', attrs={'layer': 'TEXT_DRAFT'}, props=dict(insert=[20,45], height=8, text='Проверено ⌀20')),
        extra,
    ]
    payload = dict(id=str(uuid4()), parent=page['revision_id'], manifest_sha=page['manifest_sha'],
                   base_dxf_sha=page['base_dxf_sha'], operations=edits, reviewed=False)
    assert page['dxf_to_source'][1][1] < 0
    request(base, {**payload, 'operations': [dict(op='add', type='CIRCLE', props={'radius': -3})]}, status=422)
    assert get(base)['revision_id'] == page['revision_id']

    with ThreadPoolExecutor() as pool:
        a, b = list(pool.map(lambda _: json.loads(request(base, payload)), range(2)))
    assert a == b and a['shared'] and a['revision_id'] == payload['id']
    assert get(base)['revision_id'] == a['revision_id']
    catalog = get(url + '/v1/cad-editor/training/pairs')
    assert any(row['id'] == a['revision_id'] and row['url'] == a['training_pair_url'] for row in catalog['pairs'])
    request(base, {**payload, 'id': str(uuid4())}, status=409)
    request(base, {**payload, 'reviewed': True}, status=409)
    revised = request(url + a['download_url'])
    assert sha256(revised).hexdigest() == a['corrected_sha']
    corrected = geometry.read_dxf(revised)
    assert not corrected.audit().errors
    assert corrected.entitydb[baseline['id']].dxf.linetype == 'CENTER'
    assert any(e.dxf.layer == 'CAD_HIDDEN' for e in corrected.modelspace().query('ARC'))
    assert any(e.dxf.text == 'Проверено ⌀20' for e in corrected.modelspace().query('TEXT'))
    assert any(e.dimtype == 4 for e in corrected.modelspace().query('DIMENSION'))
    assert corrected.layers.get('SOURCE_INK').is_off()

    with ZipFile(io.BytesIO(request(url + a['download_url'] + '?format=zip'))) as bundle:
        assert bundle.testzip() is None
        assert set(bundle.namelist()) == {'page-001-edited.dxf', geometry.TEXT_FONT, 'DejaVu-LICENSE.txt', 'README.txt'}
        assert bundle.read('page-001-edited.dxf') == revised
        assert len(bundle.read(geometry.TEXT_FONT)) > 1000
    windows = geometry.read_dxf(request(url + a['download_url'] + '?format=windows'))
    [windows_label] = [e for e in windows.modelspace().query('TEXT') if e.dxf.text == 'Проверено ∅20']
    assert windows.styles.get(windows_label.dxf.style).dxf.font == geometry.WINDOWS_TEXT_FONT
    assert len(windows.modelspace()) == len(corrected.modelspace())
    assert not windows.audit().errors

    with ZipFile(io.BytesIO(request(url + a['training_pair_url']))) as pair:
        metadata = json.loads(pair.read('pair.json'))
        assert metadata['schema_version'] == 'cad-feedback-pair/1.0' and metadata['operations'] == edits
        assert pair.read('corrected.dxf') == revised
        assert sha256(pair.read('original.dxf')).hexdigest() == page['base_dxf_sha']
        assert sha256(pair.read('source.png')).hexdigest() == metadata['context']['raster']['sha256']
        assert metadata['split'] == learning.split(metadata['context']['group'])
        assert 'path' not in metadata['context']['raster']

    legacy = {**payload, 'id': str(uuid4()), 'parent': a['revision_id'], 'share': False,
              'operations': [{'op': 'delete', 'id': baseline['id']}]}
    second = json.loads(request(base, legacy))
    assert second['shared'] and second['training_pair_url']
    with ZipFile(io.BytesIO(request(url + second['training_pair_url']))) as pair:
        manifest = json.loads(pair.read('pair.json'))
        assert manifest['parent'] == a['revision_id'] and baseline['id'] not in manifest['role_touched']
    state = get(url + '/v1/cad-editor/training')
    assert state['registered_pairs'] >= 1 and state['batch_unit'] == 'labeled_documents'
    latest = get(base)
    assert latest['revision_id'] == second['revision_id'] and not any(e['id'] == baseline['id'] for e in latest['entities'])
    assert request(url + a['download_url']) == revised
    def save(parent, operations, *, reviewed=False):
        return json.loads(request(base, {**payload, 'id': str(uuid4()), 'parent': parent,
                                        'operations': operations, 'reviewed': reviewed}))

    review = save(second['revision_id'], [], reviewed=True)
    after_review = get(base)
    confirmed = {e['id'] for e in after_review['entities'] if e['role_confirmed']}
    arc = next(e for e in after_review['entities'] if e['type'] == 'ARC' and e['layer'] == 'CAD_HIDDEN')
    note = next(e for e in after_review['entities'] if e['type'] == 'TEXT' and e['props']['text'] == 'Проверено ⌀20')
    assert arc['id'] in confirmed
    text_edit = save(review['revision_id'], [{'op': 'update', 'id': note['id'], 'props': {'text': 'Уточнено ⌀20'}}])
    assert {e['id'] for e in get(base)['entities'] if e['role_confirmed']} == confirmed
    moved = save(text_edit['revision_id'], [
        {'op': 'update', 'id': arc['id'], 'props': {'radius': arc['props']['radius'] + 1}}])
    assert {e['id'] for e in get(base)['entities'] if e['role_confirmed']} == confirmed - {arc['id']}
    restored = save(moved['revision_id'], [{'op': 'update', 'id': arc['id'], 'confirm_role': True}])
    assert {e['id'] for e in get(base)['entities'] if e['role_confirmed']} == confirmed
    WITNESS.write_text(json.dumps(dict(base=base.removeprefix(url), **restored)), encoding='utf-8')
    print('PASS: native CAD edits, retries, stale parent, DXF audit and automatic registration.', flush=True)
    print('PASS: role confirmation survives text edits and is invalidated by changed geometry.', flush=True)


def add_training_fixtures(settings):
    """Use isolated synthetic pages, with document-level splits known in advance."""
    files = Storage(settings)
    store = EditorStore(Queue(settings))
    batch = uuid4().hex
    groups = {'train': 2, 'validation': 2, 'test': 1}
    fixture_ids = set()
    with store.queue.connect() as db:
        for n in range(200):
            group = sha256(f'{batch}/{n}'.encode()).hexdigest()
            split = learning.split(group)
            if not groups[split]:
                continue
            groups[split] -= 1
            folder = files.path('editor-training-smoke/' + group)
            folder.mkdir(parents=True)
            image = Image.new('L', (270, 220), 255)
            draw = ImageDraw.Draw(image)
            draw.point((n % 50, 2), fill=0)
            doc = ezdxf.new('R2007')
            ops = []
            for i in range(12):
                y = 14 + i * 15
                thick = i % 2 == 0
                draw.line((20, y, 215, y), fill=0, width=7 if thick else 1)
                wrong = 'CAD_THIN' if thick else 'PART_CV'
                if wrong not in doc.layers:
                    doc.layers.new(wrong)
                ent = doc.modelspace().add_line((25,y), (205,y), dxfattribs={'layer': wrong})
                ops.append(dict(op='update', id=ent.dxf.handle, attrs={'layer': 'PART_CV' if thick else 'CAD_THIN'}))
            original = io.StringIO()
            doc.write(original)
            original = original.getvalue().encode()
            raster = io.BytesIO()
            image.save(raster, format='PNG')
            raster = raster.getvalue()

            def put(name, data):
                path = folder/name
                path.write_bytes(data)
                return dict(path=path.relative_to(files.root).as_posix(), sha256=sha256(data).hexdigest(), size_bytes=len(data))

            dest, touched, _, role_touched = geometry.apply(doc, ops)
            revision, job = str(uuid4()), str(uuid4())
            fixture_ids.add(revision)
            context = dict(group=group, format='png', dpi=300 if n % 2 else 180, job_id=job, version=1, page=0,
                           dxf_to_source=[[1,0,0],[0,1,0],[0,0,1]],
                           raster=put('source.png', raster), original_dxf=put('original.dxf', original))
            metadata = dict(context=context, shared=True, reviewed=True, touched=touched, role_touched=role_touched,
                            operations=ops, corrected_sha=sha256(dest).hexdigest(), parent=None)
            if split == 'test':
                # The older document owns the split and has no labels. The
                # same raster from another input supplies the usable revision.
                owner_id, owner_job = str(uuid4()), str(uuid4())
                original_sha = sha256(original).hexdigest()
                store.create(db, owner_job, 1, 0, owner_id, original_sha,
                             dict(metadata, context=dict(context, job_id=owner_job), reviewed=False,
                                  touched=[], role_touched=[], operations=[], corrected_sha=original_sha), original)
                replacement = next(sha256(f'{group}/duplicate/{i}'.encode()).hexdigest() for i in range(100)
                                   if learning.split(sha256(f'{group}/duplicate/{i}'.encode()).hexdigest()) != split)
                metadata['context'] = dict(context, group=replacement)
            store.create(db, job, 1, 0, revision, sha256(dest).hexdigest(), metadata, dest)
            if not any(groups.values()):
                break
    assert len(fixture_ids) == 5
    return fixture_ids


def training_smoke(url, device):
    settings = Settings.environment()
    store = EditorStore(Queue(settings))
    fixtures = add_training_fixtures(settings)
    deadline = time.monotonic() + 100
    while time.monotonic() < deadline:
        with store.queue.connect() as db:
            row = db.execute(f'SELECT pairs,report,model FROM {SCHEMA}.training_runs ORDER BY sequence DESC LIMIT 1').fetchone()
        if row and fixtures <= {p['id'] for p in row['pairs']}:
            break
        time.sleep(2)
    else:
        raise AssertionError('The background trainer did not consume the synthetic feedback.')
    pairs = [p for p in row['pairs'] if p['id'] in fixtures]
    assert len({p['group'] for p in pairs}) == 5
    [duplicate] = [p for p in pairs if p['split'] == 'test' and p['samples'] == 12]
    assert duplicate['source_group'] != duplicate['group']
    assert row['report']['training_device'] == device
    assert row['report']['status'] == 'qualified' and row['model']
    assert row['report']['evaluation']['candidate']['macro_f1'] > row['report']['evaluation']['baseline']['macro_f1']
    assert row['report']['test_evaluation']['candidate']['macro_f1'] == 1
    assert row['report']['test_evaluation']['baseline']['macro_f1'] == 0
    assert 'qualified' not in row['report']['test_evaluation']
    assert any(s['field'] == 'dpi' for s in row['report']['evaluation_slices']['test'])
    print('PASS: training worker, grouped validation, control metrics and candidate activation.',
          json.dumps({k: row['report'][k] for k in ('evaluation', 'test_evaluation', 'labeled_documents')}),
          'device:', device, flush=True)
    status = get(url + '/v1/cad-editor/training')
    assert status['suggestions_enabled']
    evidence = get(url + status['latest']['download_url'])
    assert evidence['report']['candidate']['device'] == device
    assert len(evidence['report']['predictions']['test'][0]['strokes']) == 12


def persistence_smoke(url):
    saved = json.loads(WITNESS.read_text('utf-8'))
    assert get(url + saved['base'])['revision_id'] == saved['revision_id']
    assert sha256(request(url + saved['download_url'])).hexdigest() == saved['corrected_sha']
    print('PASS: CAD revision survives service recreation.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://web:8000')
    parser.add_argument('--job')
    parser.add_argument('--exercise-training', choices=['cpu', 'cuda'])
    parser.add_argument('--persistence', action='store_true')
    args = parser.parse_args()
    if args.persistence:
        persistence_smoke(args.url)
    else:
        job_id = args.job or json.loads((VOLUME/'docker-smoke-result.json').read_text())['job_id']
        editor_smoke(args.url, job_id)
        if args.exercise_training:
            training_smoke(args.url, args.exercise_training)
