"""Learn stroke roles from approved contours on the aligned source raster."""
from collections import Counter
from hashlib import sha256
import io
import json
import os

import cv2
from ezdxf import DXFError
import numpy as np
from PIL import Image

from .cad_editor_geometry_v1 import DXF_LIMIT, fields, paths, read_dxf
from .cad_editor_store_v1 import SCHEMA, revision_dxf, verified

SCHEMA_VERSION = 'cad-stroke-role/1.0'
MAX_SAMPLES_PER_PAGE = 160
SUGGESTION_CONFIDENCE = .85
UNCONFIRMED_LAYERS = {'GEOMETRY_DRAFT', 'THIN_GEOMETRY_DRAFT'}
CURVES = {'LINE', 'LWPOLYLINE', 'ARC', 'CIRCLE', 'ELLIPSE', 'SPLINE', 'POLYLINE'}
ROLES = ('PART_CV', 'CAD_THIN', 'CAD_HIDDEN', 'AXES_CV', 'CAD_CHAIN_THICK', 'CAD_CHAIN_DOUBLE',
         'CAD_CUTTING', 'CAD_BREAK', 'CAD_BREAK_LONG', 'DIMENSION_LINES_CV', 'EXTENSION_LINES_CV', 'LEADERS_CV', 'FRAME_CV',
         'HATCH_STROKES_CV', 'TITLE_GRID_CV')


def split(group):
    bucket = int(sha256(('cad-role-v1/' + group).encode()).hexdigest()[:8], 16) % 100
    return 'train' if bucket < 70 else 'validation' if bucket < 85 else 'test'


def dpi_bucket(dpi):
    if not dpi:
        return 'unknown'
    return '<150' if dpi < 150 else '150–299' if dpi < 300 else '300+'


def raster_ink(data):
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > 16_000_000:
            raise OverflowError('Обучающий растр превышает предел.')
        gray = np.asarray(image.convert('L'))
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return ink


def features(points, mapping, ink):
    coords = np.array(points, dtype=float)
    if len(coords) < 2:
        return None
    coords = coords @ mapping[:2, :2].T + mapping[:2, 2]
    deltas = np.diff(coords, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    nonzero = lengths > 1e-5
    lengths, deltas, starts = lengths[nonzero], deltas[nonzero], coords[:-1][nonzero]
    total = lengths.sum()
    if not 4 <= total <= 1e7:
        return None
    ends = np.cumsum(lengths)
    samples = np.linspace(0, total, min(128, max(12, int(total/2))))
    indices = np.searchsorted(ends, samples, side='left').clip(0, len(ends)-1)
    directions = deltas[indices] / lengths[indices, None]
    centers = starts[indices] + directions*(samples-(ends-lengths)[indices])[:, None]
    normals = directions[:, ::-1] * [-1, 1]
    offsets = np.array([-7, -5, -3, -2, -1, 0, 1, 2, 3, 5, 7])
    x, y = np.rint(centers[:, None, :] + normals[:, None, :]*offsets[None, :, None]).astype(int).transpose(2, 0, 1)
    h, w = ink.shape
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hit = ink[y.clip(0, h-1), x.clip(0, w-1)] * valid
    center_ink = hit[:, 4:7].max(axis=1)
    if center_ink.mean() < .25:
        return None
    width = hit[:, 2:9].sum(axis=1)
    return [*hit.mean(axis=0), *np.quantile(width, [.25, .5, .75]), float(center_ink.mean()),
            float(np.abs(np.diff(center_ink.astype(float))).mean()), float(np.log1p(total/max(h, w))),
            float(np.linalg.norm(coords[-1]-coords[0])/total), *np.abs(directions).mean(axis=0),
            float(np.abs(directions[:, 0]*directions[:, 1]).mean())]


def samples(dxf, meta, files, *, include_new):
    context = meta['context']
    if context['dxf_to_source'] is None:
        return []
    doc = read_dxf(dxf)
    touched = set(meta.get('role_touched', ()))
    original_ref = context['original_dxf']
    before = read_dxf(verified(files, original_ref, limit=DXF_LIMIT))
    baselines = {e.dxf.handle: e.dxf.layer for e in before.modelspace()}
    ink = raster_ink(verified(files, context['raster'], limit=32*1024**2))
    mapping = np.asarray(context['dxf_to_source'])
    # Stratify each page by role and prioritize corrections, not entity order.
    candidates = {}
    for entity in doc.modelspace():
        d = entity.dxf
        if entity.dxftype() not in CURVES or d.layer not in ROLES:
            continue
        if not include_new and d.handle not in baselines:
            continue
        if d.handle not in touched and not meta['reviewed']:
            continue
        layer = doc.layers.get(d.layer)
        if layer.is_off() or layer.is_frozen():
            continue
        candidates.setdefault(d.layer, []).append(entity)
    per_role = max(1, MAX_SAMPLES_PER_PAGE // max(1, len(candidates)))
    result = []
    for role, entities in sorted(candidates.items()):
        entities.sort(key=lambda e: (e.dxf.handle not in touched, sha256(e.dxf.handle.encode()).digest()))
        for entity in entities[:per_role*2]:
            draw = paths(entity, fields(entity))
            if len(draw) == 1:
                row = features(draw[0].get('points', []), mapping, ink)
                if row is not None:
                    fallback = baselines.get(entity.dxf.handle)
                    if fallback == 'THIN_GEOMETRY_DRAFT':
                        fallback = 'CAD_THIN'
                    result.append((row, role, fallback))
                if sum(r[1] == role for r in result) >= per_role:
                    break
    return result


def fit(rows, *, device='cpu'):
    if not rows:
        return None
    classes = sorted({r[1] for r in rows})
    if len(classes) < 2:
        return None
    lookup = {label: i for i, label in enumerate(classes)}
    counts = Counter(r[1] for r in rows)
    x = np.asarray([r[0] for r in rows])
    targets = np.eye(len(classes))[[lookup[r[1]] for r in rows]]
    weight = np.array([1/counts[r[1]] for r in rows])
    weight /= weight.sum()
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(.035)
    x = np.column_stack([np.ones(len(x)), ((x-mean)/scale).clip(-8, 8)])
    backend = np
    if device == 'cuda':
        import cupy
        if not cupy.cuda.runtime.getDeviceCount():
            raise RuntimeError('CUDA training requested but no NVIDIA GPU is visible.')
        backend = cupy
    elif device != 'cpu':
        raise ValueError('CAD_EDITOR_TRAIN_DEVICE must be cpu or cuda.')
    x, targets, weight = map(backend.asarray, (x, targets, weight))
    coefficients = backend.zeros((x.shape[1], len(classes)))
    for _ in range(200):
        logits = x @ coefficients
        exp = backend.exp(logits - logits.max(axis=1, keepdims=True))
        error = (exp / exp.sum(axis=1, keepdims=True) - targets) * weight[:, None]
        penalty = coefficients * .02
        penalty[0] = 0
        coefficients -= .13 * (x.T @ error + penalty)
    return dict(schema_version=SCHEMA_VERSION, classes=classes, mean=mean.tolist(), scale=scale.tolist(),
                coefficients=coefficients.tolist(), device=device)


def predictions(model, rows):
    if not rows:
        return []
    x = np.asarray(rows)
    x = np.column_stack([np.ones(len(x)), ((x-model['mean'])/model['scale']).clip(-8, 8)])
    logit = x @ np.asarray(model['coefficients'])
    exp = np.exp(logit - logit.max(axis=1, keepdims=True))
    prob = exp / exp.sum(axis=1, keepdims=True)
    return [(model['classes'][int(i)], round(float(p[i]), 4)) for p, i in zip(prob, prob.argmax(axis=1), strict=True)]


def score(expected, predicted):
    labels = sorted(set(expected))
    values = {}
    for label in labels:
        hits = sum(y == p == label for y, p in zip(expected, predicted, strict=True))
        values[label] = round(2*hits/(expected.count(label)+predicted.count(label)), 6)
    return dict(macro_f1=round(sum(values.values())/max(1, len(labels)), 6), by_role=values)


def qualify(candidate, previous, rows):
    x = [r[0] for r in rows]
    expected = [r[1] for r in rows]
    observed = [r[2] for r in rows]

    def predicted(model):
        if model is None:
            return observed
        eligible = set(model['classes']) | UNCONFIRMED_LAYERS | {None}
        return [label if confidence >= SUGGESTION_CONFIDENCE and fallback in eligible else fallback
                for (label, confidence), fallback in zip(predictions(model, x), observed, strict=True)]

    baseline = score(expected, observed)
    active = score(expected, predicted(previous))
    measured = score(expected, predicted(candidate))
    # Require representation of both contour roles and no regression for either.
    critical = {'PART_CV', 'CAD_THIN'}
    promotable = (critical <= set(expected) and critical <= set(candidate['classes'])
                  and measured['macro_f1'] > max(baseline['macro_f1'], active['macro_f1']) + .001
                  and all(measured['by_role'][role] >= max(baseline['by_role'][role], active['by_role'][role])
                          for role in critical))
    return dict(baseline=baseline, active=active, candidate=measured, qualified=promotable)


FEEDBACK_QUERY = f"""
        WITH by_document AS (
            SELECT DISTINCT ON (metadata#>>'{{context,group}}', page) id, metadata, sequence
            FROM {SCHEMA}.revisions
            WHERE (metadata->>'shared')::boolean
            ORDER BY metadata#>>'{{context,group}}',page,sequence DESC
        )
        SELECT DISTINCT ON (metadata#>>'{{context,raster,sha256}}') id, metadata - 'operations' - 'touched' AS metadata, sequence
        FROM by_document ORDER BY metadata#>>'{{context,raster,sha256}}',sequence DESC
    """


def process_once(store, files, minimum=None):
    from psycopg.types.json import Jsonb
    minimum = minimum if minimum is not None else int(os.environ.get('CAD_EDITOR_TRAIN_MIN_PAIRS', '24'))
    if minimum < 1:
        raise ValueError('CAD_EDITOR_TRAIN_MIN_PAIRS must be positive.')
    with store.queue.connect() as db:
        if not db.execute('SELECT pg_try_advisory_xact_lock(23140720) AS locked').fetchone()['locked']:
            return False
        previous = db.execute(f'SELECT pairs FROM {SCHEMA}.training_runs ORDER BY sequence DESC LIMIT 1').fetchone()
        previous_ids = {p['id'] for p in previous['pairs']} if previous else set()
        queue = db.execute(FEEDBACK_QUERY).fetchall()
        ids = sorted(str(row['id']) for row in queue)
        if len(set(ids)-previous_ids) < minimum:
            return False
        first = db.execute(f'SELECT pairs FROM {SCHEMA}.training_runs ORDER BY sequence LIMIT 1').fetchone()
        initial_groups = {p['group'] for p in first['pairs']} if first else {r['metadata']['context']['group'] for r in queue}
        pairs, sample_sets = [], {'train': [], 'validation': []}
        validation_groups = set()
        for row in queue:
            identifier, meta = str(row['id']), row['metadata']
            context = meta['context']
            group = context['group']
            bucket = split(group)
            item = dict(id=identifier, group=group, split=bucket, format=context['format'],
                        dpi=dpi_bucket(context['dpi']), cohort='initial' if group in initial_groups else 'feedback')
            pairs.append(item)
            if bucket == 'test':
                continue  # Reserved pages do not participate in selection or training.
            full = store.revision(db, context['job_id'], context['version'], context['page'], identifier, full=True)
            try:
                extracted = samples(revision_dxf(full), meta, files, include_new=bucket == 'train')
            except (OSError, ValueError, OverflowError, DXFError):
                item['error'] = 'artifact_integrity_or_limit'
                continue
            item['samples'] = len(extracted)
            sample_sets[bucket].extend(extracted)
            if bucket == 'validation' and extracted:
                validation_groups.add(group)
        device = os.environ.get('CAD_EDITOR_TRAIN_DEVICE', 'cpu')
        candidate = fit(sample_sets['train'], device=device)
        report = dict(schema_version=SCHEMA_VERSION, pairs=len(pairs), split_counts=dict(Counter(p['split'] for p in pairs)),
                      examples={k: len(v) for k, v in sample_sets.items()}, validation_groups=len(validation_groups),
                      status='awaiting_labels', training_device=candidate['device'] if candidate else None)
        strata = Counter((p['split'], p['cohort'], p['format'], p['dpi']) for p in pairs)
        report['strata'] = [dict(split=s, cohort=c, format=f, dpi=d, pairs=n)
                            for (s,c,f,d), n in sorted(strata.items())]
        selected = None
        if candidate:
            report['status'] = 'trained'
            if len(validation_groups) >= 2 and len(sample_sets['validation']) >= 8:
                report['evaluation'] = qualify(candidate, store.model(db), sample_sets['validation'])
                if report['evaluation']['qualified']:
                    selected = candidate
                    report['status'] = 'qualified'
        report['candidate'] = candidate
        fingerprint = sha256(json.dumps(ids).encode()).hexdigest()
        db.execute(f"""INSERT INTO {SCHEMA}.training_runs (fingerprint,pairs,report,model) VALUES (%s,%s,%s,%s)
            ON CONFLICT (fingerprint) DO NOTHING""", (fingerprint, Jsonb(pairs), Jsonb(report), Jsonb(selected) if selected else None))
        return True


def suggestions(doc, context, model, files):
    if not model or context['dxf_to_source'] is None:
        return []
    ink = raster_ink(verified(files, context['raster'], limit=32*1024**2))
    mapping = np.asarray(context['dxf_to_source'])
    eligible = set(model['classes']) | UNCONFIRMED_LAYERS
    values = []
    for entity in doc.modelspace():
        d = entity.dxf
        if len(values) >= 5000:
            break
        if entity.dxftype() not in CURVES or d.layer not in eligible:
            continue
        layer = doc.layers.get(d.layer)
        if layer.is_off() or layer.is_frozen():
            continue
        draw = paths(entity, fields(entity))
        if len(draw) == 1:
            row = features(draw[0].get('points', []), mapping, ink)
            if row is not None:
                values.append((d.handle, d.layer, row))
    result = []
    for (handle, layer, _), (role, probability) in zip(
            values, predictions(model, [v[2] for v in values]), strict=True):
        if probability >= SUGGESTION_CONFIDENCE and role != layer:
            result.append(dict(id=handle, layer=role, score=probability))
    return sorted(result, key=lambda item: -item['score'])[:100]
