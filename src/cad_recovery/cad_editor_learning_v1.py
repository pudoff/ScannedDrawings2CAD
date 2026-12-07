"""Learn stroke roles from approved contours on the aligned source raster."""
from collections import Counter
from hashlib import sha256
import io
import json
import os
from contextlib import contextmanager
from tempfile import TemporaryFile

import cv2
from ezdxf import DXFError
import numpy as np
from PIL import Image

from .cad_editor_geometry_v1 import DXF_LIMIT, fields, paths, read_dxf
from .cad_editor_store_v1 import SCHEMA, revision_dxf, verified
from .raster_stream_v2 import PNGReader, RasterInputError
from .raster_bitspool_v1 import packed_png_ink, InkSpoolResourceError

SCHEMA_VERSION = 'cad-stroke-role/1.0'
PROTOCOL_VERSION = 'cad-stroke-role-training/3.0'
DEFAULT_BATCH_DOCUMENTS = 64
MAX_SAMPLES_PER_PAGE = 160
SUGGESTION_CONFIDENCE = .85
UNCONFIRMED_LAYERS = {'GEOMETRY_DRAFT', 'THIN_GEOMETRY_DRAFT'}
CURVES = {'LINE', 'LWPOLYLINE', 'ARC', 'CIRCLE', 'ELLIPSE', 'SPLINE', 'POLYLINE'}
ROLES = ('PART_CV', 'CAD_THIN', 'CAD_HIDDEN', 'AXES_CV', 'CAD_CHAIN_THICK', 'CAD_CHAIN_DOUBLE',
         'CAD_CUTTING', 'CAD_BREAK', 'CAD_BREAK_LONG', 'DIMENSION_LINES_CV', 'EXTENSION_LINES_CV', 'LEADERS_CV', 'FRAME_CV',
         'HATCH_STROKES_CV', 'TITLE_GRID_CV')


def role_fingerprint(entity):
    if entity.dxftype() not in CURVES or entity.dxf.layer not in ROLES:
        return None
    props = fields(entity)
    draw = paths(entity, props)
    if len(draw) != 1 or len(draw[0].get('points', ())) < 2:
        return None
    return sha256(json.dumps([entity.dxftype(), entity.dxf.layer, props, draw],
                             sort_keys=True, allow_nan=False).encode()).hexdigest()


def confirmations(doc, meta):
    saved = meta.get('role_confirmations')
    legacy = set(meta.get('role_touched', ()))
    result = {}
    for entity in doc.modelspace():
        handle = entity.dxf.handle
        if saved is not None and handle not in saved:
            continue
        if saved is None and not (meta.get('reviewed') or handle in legacy):
            continue
        fingerprint = role_fingerprint(entity)
        if fingerprint and (saved is None or saved[handle] == fingerprint):
            result[handle] = fingerprint
    return result


def batch_threshold():
    value = int(os.environ.get('CAD_EDITOR_TRAIN_MIN_PAIRS', DEFAULT_BATCH_DOCUMENTS))
    if value < 1:
        raise ValueError('CAD_EDITOR_TRAIN_MIN_PAIRS must be positive.')
    return value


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


class RasterUnavailable(OverflowError):
    pass


class StripInk:
    def __init__(self, stream, shape, threshold):
        self.stream, self.shape, self.threshold = stream, shape, threshold

    def __getitem__(self, coordinates):
        y, x = coordinates
        _, width = self.shape
        flat_y, flat_x = y.ravel(), x.ravel()
        offsets = flat_y.astype(np.int64) * width + flat_x
        order = np.argsort(offsets)
        sorted_y = flat_y[order]
        groups = np.split(order, np.flatnonzero(np.diff(sorted_y)) + 1)
        result = np.empty(x.size, dtype=np.uint8)
        for indices in groups:
            first, last = flat_x[indices[0]], flat_x[indices[-1]]
            self.stream.seek(int(flat_y[indices[0]]) * width + int(first))
            window = np.frombuffer(self.stream.read(int(last - first + 1)), dtype=np.uint8)
            result[indices] = window[flat_x[indices] - first] <= self.threshold
        return result.reshape(x.shape)


def otsu_threshold(histogram):
    counts = np.cumsum(histogram)
    totals = np.cumsum(histogram * np.arange(256))
    valid = (counts > 0) & (counts < counts[-1])
    if not valid.any():
        return 0
    scores = np.zeros(256)
    mass = counts[valid].astype(float)
    scores[valid] = (mass * totals[-1] / counts[-1] - totals[valid])**2 / (mass * (counts[-1] - mass))
    return int(np.argmax(scores))


@contextmanager
def page_ink(files, reference, size):
    if size is None or size[0] * size[1] <= 16_000_000:
        try:
            ink = raster_ink(verified(files, reference, limit=50*1024**2))
        except OverflowError as error:
            raise RasterUnavailable(str(error)) from error
        yield ink
        return
    if reference['size_bytes'] > 50*1024**2:
        raise RasterUnavailable('Растр для проверки ролей превышает 50 МиБ.')
    try:
        reader = PNGReader(files.path(reference['path']), expected_sha=reference['sha256'])
    except RasterInputError as error:
        if error.code == 'input_integrity':
            raise
        raise RasterUnavailable('Для больших листов нужен поддерживаемый PNG до 600 Мп и 32768 пикселей на сторону.') from error
    width, height = reader.meta['size_px']
    if [width, height] != list(size) or reader.meta['bytes'] != reference['size_bytes']:
        raise ValueError('Размер растра для проверки ролей изменился.')
    def same_source():
        return PNGReader(files.path(reference['path']), expected_sha=reference['sha256'])
    try:
        with packed_png_ink(reader, same_source, otsu_threshold, spool_factory=TemporaryFile) as ink:
            yield ink
    except InkSpoolResourceError as error:
        raise RasterUnavailable('Недостаточно временного места для проверки ролей; исходный растр сохранён.') from error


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


def feature_raster(context):
    return (context.get('feature_raster') or dict(reference=context['raster'], size=context.get('raster_size'),
            mapping=context['dxf_to_source'], mode='overview'))


def samples(dxf, meta, files, *, include_new, with_keys=False):
    context = meta['context']
    if context['dxf_to_source'] is None:
        return []
    doc = read_dxf(dxf)
    confirmed = confirmations(doc, meta)
    if not confirmed:
        return []
    touched = set(meta.get('role_touched', ()))
    original_ref = context['original_dxf']
    before = read_dxf(verified(files, original_ref, limit=DXF_LIMIT))
    baselines = {e.dxf.handle: e for e in before.modelspace()}
    raster = feature_raster(context)
    mapping = np.asarray(raster['mapping'])
    with page_ink(files, raster['reference'], raster['size']) as ink:
        return sample_curves(doc, baselines, before, confirmed, touched, mapping, ink, include_new,
                             np.asarray(context['dxf_to_source']) if with_keys else None)


def sample_curves(doc, baselines, before, confirmed, touched, mapping, ink, include_new, comparison):
    # Stratify each page by role and prioritize corrections, not entity order.
    candidates = {}
    for entity in doc.modelspace():
        d = entity.dxf
        if d.handle not in confirmed:
            continue
        layer = doc.layers.get(d.layer)
        if layer.is_off() or layer.is_frozen():
            continue
        candidates.setdefault(d.layer, []).append(entity)
    per_role = max(1, MAX_SAMPLES_PER_PAGE // max(1, len(candidates)))
    result = []
    for role, entities in sorted(candidates.items()):
        entities.sort(key=lambda e: (e.dxf.handle not in touched, sha256(e.dxf.handle.encode()).digest()))
        accepted = 0
        for entity in entities[:per_role*4]:
            original = baselines.get(entity.dxf.handle)
            draw = paths(entity, fields(entity))
            if len(draw) != 1 or 'points' not in draw[0]:
                continue
            stroke = draw[0]['points']
            if not include_new:
                if original is None or original.dxftype() not in CURVES:
                    continue
                layer = before.layers.get(original.dxf.layer)
                if layer.is_off() or layer.is_frozen():
                    continue
                unedited = paths(original, fields(original))
                if len(unedited) != 1 or 'points' not in unedited[0]:
                    continue
                original_stroke = unedited[0]['points']
                if len(stroke) != len(original_stroke):
                    continue
                difference = (np.asarray(stroke) - original_stroke) @ mapping[:2, :2].T
                if np.any(np.linalg.norm(difference, axis=1) > 2):
                    continue
                stroke = original_stroke
            row = features(stroke, mapping, ink)
            if row is not None:
                fallback = original.dxf.layer if original is not None else None
                if comparison is not None:
                    pixel_points = np.asarray(stroke) @ comparison[:2, :2].T + comparison[:2, 2]
                    quantized = np.rint(pixel_points * 2).astype(int).tolist()
                    key = sha256(json.dumps(min(quantized, quantized[::-1])).encode()).hexdigest()
                    result.append((row, role, fallback, key, entity.dxf.handle))
                else:
                    result.append((row, role, fallback))
                accepted += 1
                if accepted == per_role:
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
    support, inferred = Counter(expected), Counter(predicted)
    correct = Counter(y for y, p in zip(expected, predicted, strict=True) if y == p)
    values = {}
    for label in sorted(support):
        values[label] = round(2*correct[label]/(support[label]+inferred[label]), 6)
    return dict(macro_f1=round(sum(values.values())/max(1, len(values)), 6), by_role=values, support=dict(support))


def evaluated_labels(candidate, previous, rows):
    x = [r[0] for r in rows]
    expected = [r[1] for r in rows]
    fallbacks = [r[2] for r in rows]
    observed = ['CAD_THIN' if layer == 'THIN_GEOMETRY_DRAFT' else layer for layer in fallbacks]

    def predicted(model):
        if model is None:
            return observed
        eligible = set(model['classes']) | UNCONFIRMED_LAYERS
        return [label if confidence >= SUGGESTION_CONFIDENCE and raw in eligible else fallback
                for (label, confidence), raw, fallback in zip(predictions(model, x), fallbacks, observed, strict=True)]

    return expected, observed, predicted(previous), predicted(candidate)


def evaluate(candidate, previous, rows):
    expected, observed, prior, inferred = evaluated_labels(candidate, previous, rows)
    baseline = score(expected, observed)
    active = score(expected, prior)
    measured = score(expected, inferred)
    return dict(baseline=baseline, active=active, candidate=measured,
                delta_macro_f1=round(measured['macro_f1'] - baseline['macro_f1'], 6),
                changed=sum(a != b for a, b in zip(observed, inferred, strict=True)))


def qualify(candidate, previous, rows):
    evaluation = evaluate(candidate, previous, rows)
    baseline, active, measured = (evaluation[k] for k in ('baseline', 'active', 'candidate'))
    # Require representation of both contour roles and no regression for either.
    critical = {'PART_CV', 'CAD_THIN'}
    promotable = (critical <= measured['by_role'].keys() and critical <= set(candidate['classes'])
                  and measured['macro_f1'] > max(baseline['macro_f1'], active['macro_f1']) + .001
                  and all(measured['by_role'][role] >= max(baseline['by_role'][role], active['by_role'][role])
                          for role in critical))
    return dict(evaluation, qualified=promotable)


def evaluation_slices(candidate, active, pages):
    groups = {}
    for item, rows in pages:
        for field in ('cohort', 'format', 'dpi', 'raster_mode'):
            groups.setdefault((field, item[field]), []).append((item['group'], rows))
    return [dict(field=field, value=value, documents=len({group for group, _ in members}),
                 **evaluate(candidate, active, [row for _, rows in members for row in rows]))
            for (field, value), members in sorted(groups.items())]


def evaluation_predictions(candidate, active, pages):
    report = []
    for item, rows in pages:
        expected, baseline, previous, inferred = evaluated_labels(candidate, active, rows)
        probabilities = predictions(candidate, [row[0] for row in rows])
        report.append(dict(revision_id=item['id'], group=item['group'], raster_mode=item['raster_mode'],
            strokes=[dict(handle=row[4], stroke_sha256=row[3], label=label, baseline=before,
                          active=old, prediction=new, suggested=guess, probability=probability)
                     for row, label, before, old, new, (guess, probability) in zip(
                         rows, expected, baseline, previous, inferred, probabilities, strict=True)]))
    return report


FEEDBACK_QUERY = f"""
        WITH by_document AS (
            SELECT DISTINCT ON (metadata#>>'{{context,group}}', page) id, metadata, sequence
            FROM {SCHEMA}.revisions
            WHERE (metadata->>'shared')::boolean
            ORDER BY metadata#>>'{{context,group}}',page,sequence DESC
        )
        SELECT id, metadata - 'operations' - 'touched' AS metadata, sequence FROM by_document
    """


LABEL_FILTER = """jsonb_typeof(metadata#>'{context,dxf_to_source}') = 'array'
    AND COALESCE(metadata->'role_confirmations' <> '{}'::jsonb,
        (metadata->>'reviewed')::boolean OR metadata->'role_touched' <> '[]'::jsonb)"""

TRAINING_QUERY = f"""
    WITH current_revisions AS (
        SELECT DISTINCT ON (job_id, page) id, metadata - 'operations' - 'touched' AS metadata, sequence
        FROM {SCHEMA}.revisions
        WHERE (metadata->>'shared')::boolean
        ORDER BY job_id, page, sequence DESC
    )
    SELECT id, metadata, sequence FROM current_revisions WHERE {LABEL_FILTER}
    ORDER BY sequence DESC
    """

GROUP_QUERY = f"""
    SELECT metadata#>>'{{context,group}}' AS source, metadata#>>'{{context,raster,sha256}}' AS raster,
           min(sequence) AS first_sequence
    FROM {SCHEMA}.revisions WHERE (metadata->>'shared')::boolean
    GROUP BY 1, 2 ORDER BY 3
"""


def canonical_groups(rows):
    parents, first, raster_owner = {}, {}, {}

    def root(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    for row in rows:
        group, raster = row['source'], row['raster']
        parents.setdefault(group, group)
        first.setdefault(group, row['first_sequence'])
        owner = raster_owner.setdefault(raster, group)
        a, b = sorted((root(owner), root(group)), key=first.__getitem__)
        parents[b] = a
    return {group: root(group) for group in parents}


def pair_group(db, source):
    return canonical_groups(db.execute(GROUP_QUERY)).get(source, source)


CONSUMED_QUERY = f"""SELECT report->'consumed_groups' AS groups FROM {SCHEMA}.training_runs
    WHERE report->>'protocol' IN ('cad-stroke-role-training/2.0', %s)
        AND report ? 'consumed_groups' ORDER BY sequence DESC LIMIT 1"""


def consumed_documents(db):
    row = db.execute(CONSUMED_QUERY, (PROTOCOL_VERSION,)).fetchone()
    return set(row['groups']) if row else set()


def training_progress(db):
    registered = db.execute(f'SELECT count(*) AS total FROM ({FEEDBACK_QUERY}) AS pairs').fetchone()['total']
    groups = canonical_groups(db.execute(GROUP_QUERY))
    documents = {groups.get(row['group'], row['group']) for row in db.execute(
        f"SELECT DISTINCT metadata#>>'{{context,group}}' AS \"group\" FROM ({TRAINING_QUERY}) AS pairs")}
    consumed = {groups.get(group, group) for group in consumed_documents(db)}
    return dict(registered_pairs=registered, eligible_pairs=registered, label_candidate_documents=len(documents),
                pending_label_candidate_documents=len(documents - consumed),
                batch_threshold=batch_threshold(), batch_unit='labeled_documents')


def select_raster_revisions(candidates):
    by_raster = {}
    for item, rows in candidates:
        by_raster.setdefault(item['raster_sha256'], []).append((item, rows))
    for representatives in by_raster.values():
        labels = {}
        for _, rows in representatives:
            for row in rows:
                labels.setdefault(row[3], set()).add(row[1])
        conflicts = {key for key, roles in labels.items() if len(roles) > 1}
        ranked = []
        for item, rows in representatives:
            available = list({row[3]: row for row in rows if row[3] not in conflicts}.values())
            item['conflicting_labels'] = sum(row[3] in conflicts for row in rows)
            item['usable_samples'] = len(available)
            item['samples'] = 0
            ranked.append((item, available))
        best, rows = max(ranked, key=lambda pair: len(pair[1]))
        if rows:
            best['samples'] = len(rows)
            best['selected'] = True
            yield best, rows


def process_once(store, files, minimum=None):
    from psycopg.types.json import Jsonb
    minimum = batch_threshold() if minimum is None else minimum
    if minimum < 1:
        raise ValueError('The training batch must contain at least one document.')
    with store.queue.connect() as db:
        db.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ')
        if not db.execute('SELECT pg_try_advisory_xact_lock(23140720) AS locked').fetchone()['locked']:
            return False
        groups = canonical_groups(db.execute(GROUP_QUERY))
        consumed = {groups.get(group, group) for group in consumed_documents(db)}
        queue = db.execute(TRAINING_QUERY).fetchall()
        if len({groups[r['metadata']['context']['group']] for r in queue} - consumed) < minimum:
            return False
        ids = sorted(str(row['id']) for row in queue)
        fingerprint = sha256(json.dumps([PROTOCOL_VERSION, minimum, ids, sorted(groups.items())]).encode()).hexdigest()
        if db.execute(f'SELECT 1 FROM {SCHEMA}.training_runs WHERE fingerprint=%s', (fingerprint,)).fetchone():
            return False
        first = db.execute(f"""SELECT pairs FROM {SCHEMA}.training_runs
            WHERE report->>'protocol' = %s AND report ? 'consumed_groups' ORDER BY sequence LIMIT 1""",
                           (PROTOCOL_VERSION,)).fetchone()
        initial_groups = ({groups.get(p['group'], p['group']) for p in first['pairs']} if first
                          else {groups[r['metadata']['context']['group']] for r in queue})
        active_run = db.execute(f'SELECT pairs FROM {SCHEMA}.training_runs WHERE model IS NOT NULL '
                                'ORDER BY sequence DESC LIMIT 1').fetchone()
        active_training_groups = {groups.get(p['group'], p['group']) for p in (active_run or {}).get('pairs', [])
                                  if p['split'] == 'train' and p.get('samples', 0)}
        pairs, sample_sets = [], {name: [] for name in ('train', 'validation', 'test')}
        evaluation_pages = {name: [] for name in ('validation', 'test')}
        label_groups = {name: set() for name in sample_sets}
        validation_role_groups = {role: set() for role in ('PART_CV', 'CAD_THIN')}
        candidates = []
        for row in queue:
            identifier, meta = str(row['id']), row['metadata']
            context = meta['context']
            group = groups[context['group']]
            bucket = split(group)
            raster = feature_raster(context)
            item = dict(id=identifier, group=group, source_group=context['group'], split=bucket, format=context['format'],
                        dpi=dpi_bucket(context['dpi']), cohort='initial' if group in initial_groups else 'feedback',
                        raster_mode=raster['mode'], raster_sha256=context['raster']['sha256'])
            pairs.append(item)
            if bucket != 'train' and group in active_training_groups:
                item['error'] = 'active_model_train_overlap'
                continue
            try:
                full = store.revision(db, context['job_id'], context['version'], context['page'], identifier, full=True)
                extracted = samples(revision_dxf(full), meta, files, include_new=bucket == 'train', with_keys=True)
            except RasterUnavailable:
                item['error'] = 'raster_unavailable'
                continue
            except (OSError, ValueError, OverflowError, DXFError, KeyError):
                item['error'] = 'artifact_integrity_or_limit'
                continue
            candidates.append((item, extracted))
        for item, extracted in select_raster_revisions(candidates):
            bucket, group = item['split'], item['group']
            sample_sets[bucket].extend(row[:3] for row in extracted)
            label_groups[bucket].add(group)
            if bucket in evaluation_pages:
                evaluation_pages[bucket].append((item, extracted))
            if bucket == 'validation':
                for role in {r[1] for r in extracted} & validation_role_groups.keys():
                    validation_role_groups[role].add(group)
        labeled = set.union(*label_groups.values())
        new_groups = labeled - consumed
        device = os.environ.get('CAD_EDITOR_TRAIN_DEVICE', 'cpu')
        candidate = fit(sample_sets['train'], device=device) if len(new_groups) >= minimum else None
        validation_minimum = max(2, min(8, minimum // 8))
        enough_validation = (len(label_groups['validation']) >= validation_minimum
                             and all(len(groups) >= 2 for groups in validation_role_groups.values()))
        report = dict(schema_version=SCHEMA_VERSION, pairs=len(pairs), split_counts=dict(Counter(p['split'] for p in pairs)),
                      protocol=PROTOCOL_VERSION, examples={k: len(v) for k, v in sample_sets.items()},
                      labeled_documents={k: len(v) for k, v in label_groups.items()},
                      new_labeled_documents=len(new_groups),
                      validation_role_documents={k: len(v) for k, v in validation_role_groups.items()},
                      minimum_validation_documents=validation_minimum, sufficient_validation=enough_validation,
                      evaluation=None, test_evaluation=None,
                      status='awaiting_labels', training_device=candidate['device'] if candidate else None)
        strata = Counter((p['split'], p['cohort'], p['format'], p['dpi']) for p in pairs)
        report['strata'] = [dict(split=s, cohort=c, format=f, dpi=d, pairs=n)
                            for (s,c,f,d), n in sorted(strata.items())]
        report['conflicting_labels'] = sum(p.get('conflicting_labels', 0) for p in pairs)
        report['excluded_pairs'] = dict(Counter(p['error'] for p in pairs if 'error' in p))
        selected = None
        if candidate:
            report['status'] = 'trained'
            active = store.model(db)
            if sample_sets['validation']:
                report['evaluation'] = qualify(candidate, active, sample_sets['validation'])
                report['evaluation']['qualified'] &= enough_validation
                if report['evaluation']['qualified']:
                    selected = candidate
                    report['status'] = 'qualified'
            if sample_sets['test']:
                report['test_evaluation'] = evaluate(candidate, active, sample_sets['test'])
            report['evaluation_slices'] = {bucket: evaluation_slices(candidate, active, pages)
                                           for bucket, pages in evaluation_pages.items()}
            report['predictions'] = {bucket: evaluation_predictions(candidate, active, pages)
                                     for bucket, pages in evaluation_pages.items()}
            if enough_validation:
                report['consumed_groups'] = sorted(consumed | labeled)
        report['candidate'] = candidate
        db.execute(f"""INSERT INTO {SCHEMA}.training_runs (fingerprint,pairs,report,model) VALUES (%s,%s,%s,%s)
            ON CONFLICT (fingerprint) DO NOTHING""", (fingerprint, Jsonb(pairs), Jsonb(report), Jsonb(selected) if selected else None))
        return True


def suggestions(doc, context, model, files):
    if not model or context['dxf_to_source'] is None:
        return []
    raster = feature_raster(context)
    with page_ink(files, raster['reference'], raster['size']) as ink:
        return suggest_curves(doc, model, np.asarray(raster['mapping']), ink)


def suggest_curves(doc, model, mapping, ink):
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
