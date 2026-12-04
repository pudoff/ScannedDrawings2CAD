"""Read-only proposals over the final C12 document, with explicit source claims.

No exporter, arc repair, curve archival or layer change runs here. Native objects
remain authoritative; the finalizer may consume only the returned residual and
explicitly transfer the same bound TEXT literal into its native dimension.
"""
from copy import deepcopy
import hashlib
import json
import math

import cv2
import numpy as np
from ezdxf.lldxf.tagwriter import TagCollector

from .cad_editor_geometry_v1 import fields, paths
from .diameter_shelf_recovery_v1 import recover_shelves
from .native_annotation_export_v1 import APPID, provenance
from .native_dimension_recovery_v1 import owned_observations, overlaps_owned_label, local_coverage, norm, segment
from .native_dimension_recovery_v2 import recover

POLICY = dict(version='unified-annotation-candidates/1.0', maximum_working_pixels=4000000,
              head_limit=128, label_limit=500, local_ocr_call_limit=24,
              local_linear_maximum_length_px=700, maximum_native_segments=500000,
              native_parallel_angle_deg=8., native_distance_px=2.,
              native_coincident_minimum_px=12., native_coincident_arrow_lengths=1.,
              native_objects_immutable=True, shared_geometry_pixels_protected=True,
              literal_policy='unchanged except equivalent diameter glyph encoding',
              physical_units_confirmed=False, exhaustive_search=False)


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def proposal_digest(proposal):
    return object_sha(_plain(proposal))


def document_digest(document):
    """Stable in-memory fingerprint including resources and annotation XRECORDs.

    ezdxf's Drawing._setup_metadata replaces $TDCREATE with the current time on
    every read. Exclude that generated value only; the finalizer separately binds
    the exact original DXF bytes and all other header/entity values stay guarded.
    """
    return object_sha(dict(
        header=[(name, repr(document.header[name])) for name in sorted(document.header.varnames())
                if name != '$TDCREATE'],
        entities=[(entity.dxf.handle, [(tag.code, repr(tag.value)) for tag in TagCollector.dxftags(entity)])
                  for entity in sorted(document.entitydb.values(), key=lambda row: row.dxf.handle)
                  if entity.is_alive],
        modelspace=[entity.dxf.handle for entity in document.modelspace()]))


def _visible(doc, entity):
    layer = doc.layers.get(entity.dxf.layer)
    return not (layer.is_off() or layer.is_frozen() or entity.dxf.get('invisible', 0))


def _polygon(shape, points):
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all() or abs(cv2.contourArea(points.astype(np.float32))) == 0):
        raise ValueError('Valid source polygon required')
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(points).astype(np.int32), 1)
    return mask > 0


def _polygon_hits(mask, points):
    points = np.asarray(points, dtype=float)
    if not np.isfinite(points).all():
        raise ValueError('Valid source polygon required')
    low = np.maximum(0, np.floor(points.min(0)).astype(int))
    high = np.minimum(mask.shape[::-1], np.ceil(points.max(0)).astype(int)+1)
    if np.any(high <= low):
        return False
    x, y = low
    right, bottom = high
    return bool(np.any(_polygon((bottom-y, right-x), points-low) & mask[y:bottom, x:right]))


def _c12_owners(doc, annotations, relations, transfer, source_sha):
    """Resolve C12's ledger-linked owners without modifying its frozen schema."""
    heads, labels = set(), set()
    linked = {entity.dxf.handle: provenance(entity)
              for entity in doc.modelspace().query('DIMENSION ARC_DIMENSION LEADER MULTILEADER')
              if entity.has_xdata(APPID)}
    linked = {handle: proof for handle, proof in linked.items() if 'source_transfer_ledger_sha256' in proof}
    if not linked and transfer is None:
        return heads, labels
    if transfer is None or relations is None:
        raise ValueError('C12 dimensions require their relation and transfer ledgers')
    if transfer['source_pixel_sha256'] != source_sha or relations['source_sha256'] != source_sha:
        raise ValueError('C12 ownership ledger belongs to another source')
    relation_map = {row['id']: row for row in relations['relations']}
    if len(relation_map) != len(relations['relations']):
        raise ValueError('Duplicate C12 relation identity')
    seen = set()
    for row in transfer['ledger']:
        handle = row['dimension_handle']
        if handle in seen or handle not in linked:
            raise ValueError('C12 ledger does not identify a unique native dimension')
        seen.add(handle)
        proof = linked[handle]
        relation = relation_map[row['relation_id']]
        payload = {key: value for key, value in row.items() if key not in ('dimension_handle', 'dimension_proof')}
        if (row['source_pixel_sha256'] != source_sha or relation['source_pixel_sha256'] != source_sha
                or proof != row['dimension_proof'] or proof['binding'] != annotations['binding']
                or proof['source_transfer_ledger_sha256'] != object_sha(payload)
                or proof['source_relation_sha256'] != object_sha(relation)):
            raise ValueError('C12 dimension, relation and ownership ledger disagree')
        observed = {item['ocr_line_id'] for item in proof['observed_texts']}
        if observed != set(relation['ocr_line_ids']):
            raise ValueError('C12 dimension text ownership differs')
        heads.update(relation['head_ids'])
        labels.update(observed)
    if seen != set(linked):
        raise ValueError('C12 native dimension is missing from its ownership ledger')
    if not heads <= {row['id'] for row in annotations['heads']} or not labels <= {row['id'] for row in annotations['lines']}:
        raise ValueError('C12 owners are missing from the bound observations')
    return heads, labels


def _native_curves(doc, shape):
    curves = []
    count = 0
    for entity in doc.modelspace().query('LINE ARC CIRCLE LWPOLYLINE POLYLINE ELLIPSE SPLINE'):
        if not _visible(doc, entity):
            continue
        for path in paths(entity, fields(entity)):
            points = np.asarray(path.get('points', []), dtype=float).reshape(-1, 2).copy()
            if len(points) < 2:
                continue
            points[:, 1] = shape[0] - 1 - points[:, 1]
            if path.get('closed') and not np.allclose(points[0], points[-1]):
                points = np.vstack((points, points[0]))
            count += len(points) - 1
            if count > POLICY['maximum_native_segments']:
                raise OverflowError('Native geometry protection segment budget exceeded')
            curves.append((entity.dxf.handle, points))
    return curves


def _coincident_native(proposal, curves):
    """Crossings are allowed; a continuous parallel native shaft is not copied.

    Withhold a run within 2 px and 8 degrees for at least max(12 px, one
    observed arrow length). The rule applies to shafts/extensions/shelves, not
    just LINE handles, so an existing CIRCLE cannot become an angular duplicate.
    """
    limit = max(POLICY['native_coincident_minimum_px'], float(np.median(
        [head['length'] for head in proposal['heads']])) * POLICY['native_coincident_arrow_lengths'])
    cosine = math.cos(math.radians(POLICY['native_parallel_angle_deg']))
    distance = POLICY['native_distance_px']
    for path in proposal['paths']:
        p = np.asarray(path, dtype=float)
        if len(p) < 2:
            continue
        tangent = np.gradient(p, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1).clip(1e-8)[:, None]
        low, high = p.min(0) - distance, p.max(0) + distance
        for handle, native in curves:
            if np.any(native.max(0) < low) or np.any(native.min(0) > high):
                continue
            match = np.zeros(len(p), bool)
            for a, b in zip(native[:-1], native[1:]):
                if np.any(np.maximum(a, b) < low) or np.any(np.minimum(a, b) > high):
                    continue
                vector = b - a
                length = norm(vector)
                if length < 1e-8:
                    continue
                axis = vector / length
                delta = p - a
                along = delta @ axis
                normal = np.abs(delta[:, 0] * axis[1] - delta[:, 1] * axis[0])
                match |= ((along >= 0) & (along <= length) & (normal <= distance)
                          & (np.abs(tangent @ axis) >= cosine))
            run = 0.
            for index in range(1, len(p)):
                run = run + norm(p[index] - p[index - 1]) if match[index] and match[index - 1] else 0.
                if run >= limit:
                    return dict(handle=handle, coincident_length_px=run, limit_px=limit)
    return None


def _literal(value):
    return value.strip().replace('%%c', '⌀').replace('%%d', '°').replace('Ø', '⌀').replace('∅', '⌀').replace('ø', '⌀')


def _displayed(proposal):
    return ('⌀' if proposal['kind'] == 'diameter' else 'R' if proposal['kind'] == 'radius' else '') + proposal['text']


def _shared_ink(source, proposal):
    """Protect transverse source strokes even before they become native curves."""
    protected = np.zeros(source.shape, np.uint8)
    for path in proposal['paths']:
        points = np.asarray(path, dtype=float)
        if len(points) < 2:
            continue
        tangent = np.gradient(points, axis=0)
        normal = tangent[:, ::-1] * [-1, 1]
        normal /= np.linalg.norm(normal, axis=1).clip(1e-8)[:, None]
        through = local_coverage(source, points + 4*normal) & local_coverage(source, points - 4*normal)
        for head in proposal['heads']:
            through &= np.linalg.norm(points-head['tip'], axis=1) > head['length']+1
        for point in np.rint(points[through]).astype(int):
            cv2.circle(protected, tuple(point), 2, 1, -1)
    for head in proposal['heads']:
        direction = head['direction']
        normal = np.array([-direction[1], direction[0]])
        flank = max(4, .7*norm(head['polygon'][1]-head['polygon'][2])+2)
        for angle in (-45, -30, -15, 0, 15, 30, 45):
            theta = math.radians(angle)
            cross = math.cos(theta)*normal + math.sin(theta)*direction
            offsets = np.arange(flank, flank+5)[:, None]*cross
            for point in segment(head['tip'], head['tip']-direction*head['length']):
                if local_coverage(source, point+offsets).all() and local_coverage(source, point-offsets).all():
                    a, b = np.rint(point + np.array([-flank, flank])[:, None]*cross).astype(int)
                    cv2.line(protected, tuple(a), tuple(b), 1, 2)
    return protected > 0


def _text_transfers(doc, annotations, proposal):
    transfers = []
    label = proposal['label']
    for entity in doc.modelspace().query('TEXT MTEXT'):
        if not _visible(doc, entity):
            continue
        if not entity.has_xdata(APPID):
            # Unknown TEXT is protected geometrically by the final source mask;
            # no guessed handle may be hidden.
            continue
        proof = provenance(entity)
        polygon = proof.get('polygon_px')
        if polygon is None or not overlaps_owned_label(label['polygon'], [np.asarray(polygon, np.float32)]):
            continue
        raw = entity.dxf.text if entity.dxftype() == 'TEXT' else entity.plain_text()
        if (proof.get('binding') != annotations['binding'] or proof.get('raw') != raw
                or _literal(raw) != _literal(label['text']) or _literal(raw) != _literal(_displayed(proposal))):
            raise ValueError('Visible native text conflicts with candidate literal or source')
        if 'local_ocr' in label or proof.get('ocr_line_id') != label['id']:
            raise ValueError('Visible text requires its exact bound OCR identity')
        if not np.array_equal(np.asarray(polygon), np.asarray(label['polygon'])):
            raise ValueError('Visible text source polygon differs')
        transfers.append(dict(handle=entity.dxf.handle, ocr_line_id=label['id'], literal=raw,
                              original_layer=entity.dxf.layer, provenance_sha256=object_sha(proof)))
    if len(transfers) > 1:
        raise ValueError('More than one visible native text owns the candidate label')
    return transfers


def _transferable_text_ids(doc, annotations):
    """Generic 'consumed' includes TEXT publication, not just dimension owners."""
    lines = {row['id']: row for row in annotations['lines']}
    matches = {}
    for entity in doc.modelspace().query('TEXT MTEXT'):
        if not _visible(doc, entity) or not entity.has_xdata(APPID):
            continue
        proof = provenance(entity)
        identity = proof.get('ocr_line_id')
        row = lines.get(identity)
        raw = entity.dxf.text if entity.dxftype() == 'TEXT' else entity.plain_text()
        if (row is not None and proof.get('binding') == annotations['binding'] and proof.get('raw') == raw == row['raw']
                and np.array_equal(np.asarray(proof.get('polygon_px')), np.asarray(row['polygon_px']))):
            matches[identity] = matches.get(identity, 0) + 1
    return {identity for identity, count in matches.items() if count == 1}


def propose(packet, annotations, doc, *, residual, geometry_owned, annotation_owned,
            paired_relations=None, paired_transfer=None, consumed_ocr_line_ids=(), recognize=None):
    gray = packet['gray']
    if gray.dtype != np.uint8 or gray.ndim != 2 or gray.size > POLICY['maximum_working_pixels']:
        raise ValueError('Bounded uint8 working source required')
    shape = gray.shape
    masks = dict(residual=residual, geometry_owned=geometry_owned, annotation_owned=annotation_owned)
    if any(mask.dtype != bool or mask.shape != shape for mask in masks.values()):
        raise ValueError('Aligned final C12 ownership masks required')
    raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    source = raw > 0
    if (np.any(residual & geometry_owned) or np.any(residual & annotation_owned)
            or np.any(geometry_owned & annotation_owned)
            or not np.array_equal(residual | geometry_owned | annotation_owned, source)):
        raise ValueError('Final C12 source ownership is not an exact disjoint partition')
    source_sha = array_sha(gray)
    if annotations['binding']['source_pixel_sha256'] != source_sha or doc.units != 0:
        raise ValueError('Unitless C12 document and source-bound observations required')
    before = document_digest(doc)
    c12_heads, c12_labels = _c12_owners(doc, annotations, paired_relations, paired_transfer, source_sha)
    observations = deepcopy(annotations)
    dim_observations = {**annotations, 'consumed_ocr_line_ids': []}
    _, dimension_labels, _ = owned_observations(doc, dim_observations)
    for entity in doc.modelspace().query('DIMENSION ARC_DIMENSION LEADER MULTILEADER'):
        if entity.has_xdata(APPID):
            dimension_labels.update(row['ocr_line_id'] for row in provenance(entity).get('observed_texts', ()))
    dimension_labels |= c12_labels
    transferable = _transferable_text_ids(doc, annotations) - dimension_labels
    observations['consumed_head_ids'] = sorted(set(observations.get('consumed_head_ids', ())) | c12_heads)
    observations['consumed_ocr_line_ids'] = sorted(((set(observations.get('consumed_ocr_line_ids', ()))
        | set(consumed_ocr_line_ids)) - transferable) | dimension_labels)
    used_heads, used_labels, used_polygons = owned_observations(doc, observations)
    head_polygons = [np.asarray(row['polygon_px'], np.float32) for row in observations['heads'] if row['id'] in used_heads]
    rejections = []
    free_heads = []
    for head in observations['heads']:
        if (head['id'] in used_heads or overlaps_owned_label(head['polygon_px'], head_polygons)
                or _polygon_hits(annotation_owned, head['polygon_px'])):
            rejections.append(dict(stage='source_ownership', head_ids=[head['id']], reason='head_already_owned_or_spatial_alias'))
        else:
            free_heads.append(head)
    observations['heads'] = free_heads
    observations['lines'] = [row for row in observations['lines']
                             if row['id'] not in used_labels and not overlaps_owned_label(row['polygon_px'], used_polygons)]
    # Keep consumed polygons available to R5 even after IDs/heads are removed.
    observations['lines'].extend(row for row in annotations['lines'] if row['id'] in used_labels)
    available_labels = sum(1 for row in observations['lines'] if row['id'] not in used_labels
                           and row['raw'].strip() and len(row['raw'].strip()) <= 16)
    calls = []

    def instrumented(pixels):
        calls.append(dict(size_px=list(pixels.shape[::-1])))
        return recognize(pixels)

    generated = recover(gray, source | (gray < 205), observations, doc,
                        recognize=instrumented if recognize is not None else None)
    generated = recover_shelves(source | (gray < 205), generated)
    curves = _native_curves(doc, shape)
    ocr_areas = np.zeros(shape, np.uint8)
    for line in annotations['lines']:
        cv2.fillConvexPoly(ocr_areas, np.rint(line['polygon_px']).astype(np.int32), 1)
    ocr_areas = ocr_areas > 0
    _, identities, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    accepted, operations, claims = [], [], []
    total = np.zeros(shape, bool)
    for proposal in generated:
        decision = dict(stage='candidate_admission', head_ids=[h['id'] for h in proposal['heads']],
                        ocr_line_id=proposal['label']['id'], kind=proposal['kind'])
        try:
            conflict = _coincident_native(proposal, curves)
            if conflict:
                decision['native_conflict'] = conflict
                raise ValueError('Extended coincidence with native geometry requires an explicit transfer')
            text_transfer = _text_transfers(doc, annotations, proposal)
            region = _polygon(shape, proposal['label']['polygon'])
            ids, counts = np.unique(identities[region & source], return_counts=True)
            whole = ids[counts == stats[ids, cv2.CC_STAT_AREA]]
            glyph = np.isin(identities, whole)
            if not whole.size:
                raise ValueError('Candidate label has no whole source glyph components')
            if np.any(glyph & geometry_owned) or (np.any(glyph & annotation_owned) and not text_transfer):
                raise ValueError('Candidate text pixels already have a different owner')
            if text_transfer and not np.all(annotation_owned[glyph]):
                raise ValueError('Visible bound text is not wholly owned by the annotation partition')
            claim = np.zeros(shape, np.uint8)
            for path in proposal['paths']:
                cv2.polylines(claim, [np.rint(path).astype(np.int32)], False, 1, 3)
            for head in proposal['heads']:
                cv2.fillConvexPoly(claim, np.rint(head['polygon']).astype(np.int32), 1)
            body = (claim > 0) & source
            if np.any(body & annotation_owned & ~glyph):
                raise ValueError('Dimension stroke overlaps an already owned annotation')
            # Native crossings/tangencies remain native. No source pixels are
            # taken from LINE/ARC/CIRCLE or from other existing annotations.
            protected = geometry_owned | _shared_ink(source, proposal) | (ocr_areas & ~region)
            protected_shared = int(np.count_nonzero(body & protected))
            claim = ((body & ~protected) | glyph) & residual
            if np.any(claim & total):
                raise ValueError('Competing recovered dimensions claim the same residual pixels')
            if not claim.any():
                raise ValueError('No unowned residual support for an additional dimension')
            index = len(accepted)
            operations.append(dict(id='unified-dimension/'+proposal_digest(proposal)[:24], proposal_index=index,
                kind=proposal['kind'], head_ids=decision['head_ids'],
                ocr_line_ids=[] if 'local_ocr' in proposal['label'] else [proposal['label']['id']],
                proposal_sha256=proposal_digest(proposal), residual_claim_sha256=array_sha(claim),
                residual_pixels=int(claim.sum()), text_transfer=text_transfer,
                protected_shared_pixels=protected_shared))
            accepted.append(proposal)
            claims.append(claim)
            total |= claim
        except ValueError as error:
            rejections.append(dict(decision, reason=str(error)))
    if document_digest(doc) != before:
        raise ValueError('Read-only proposal generation changed the C12 document')
    return dict(schema_version='unified-annotation-candidates/1.0', policy=deepcopy(POLICY),
        binding=deepcopy(annotations['binding']), baseline_doc_sha256=before, source_pixel_sha256=source_sha,
        mask_sha256={name: array_sha(mask) for name, mask in masks.items()},
        proposals=accepted, operations=operations, masks=claims, total_mask=total, rejections=rejections,
        coverage=dict(input_heads=len(annotations['heads']), available_heads=len(free_heads),
            processed_head_prefix=min(len(free_heads), POLICY['head_limit']),
            head_prefix_limited=len(free_heads) > POLICY['head_limit'],
            input_labels=len(annotations['lines']), label_limit=POLICY['label_limit'],
            available_label_count=available_labels, label_budget_exceeded=available_labels > POLICY['label_limit'],
            actual_local_ocr_calls=len(calls), local_ocr_calls=calls,
            transferable_native_text_ids=sorted(transferable),
            local_ocr_call_limit=POLICY['local_ocr_call_limit'],
            local_linear_maximum_length_px=POLICY['local_linear_maximum_length_px'],
            exhaustive=False, generated_candidates=len(generated), admitted_candidates=len(accepted)))
