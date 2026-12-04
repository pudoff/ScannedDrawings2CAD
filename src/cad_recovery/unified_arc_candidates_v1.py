"""Explicit, source-bound ARC joins; proposing never mutates CAD or ink owners.

This deliberately narrow transfer retains an identical fitted circle. It does
not refit curves, create CIRCLEs, consume bridge pixels or choose a branch.
"""
from collections import Counter
from copy import deepcopy
import math

import cv2
import numpy as np
from ezdxf.lldxf.tagwriter import TagCollector

from .cad_object_export_v2 import APPID, _provenance, read_provenance
from .cad_line_export_v3 import _record
from .native_annotation_export_v1 import APPID as ANNOTATION_APPID, provenance as annotation_provenance
from .unified_annotation_candidates_v1 import array_sha, document_digest, object_sha

ARCHIVE_LAYER = 'UNIFIED_ARC_SOURCE_REVIEW'
POLICY = dict(version='unified-arc-candidates/1.0', maximum_arcs=400,
              minimum_radius_px=12., maximum_gap_length_px=5.,
              circle_model_tolerance_px=1e-7, ink_support_radius_px=1,
              bridge_samples=9, complete_circle_join_allowed=False,
              geometry_owned_mask_changed=False, physical_units_confirmed=False,
              exhaustive=False, quality_admitted=False)


def operation_digest(operation):
    return object_sha({key: value for key, value in operation.items() if key != 'operation_sha256'})


def _visible(doc, entity):
    layer = doc.layers.get(entity.dxf.layer)
    return not (layer.is_off() or layer.is_frozen() or entity.dxf.get('invisible', 0))


def _tags(entity):
    return [[tag.code, repr(tag.value)] for tag in TagCollector.dxftags(entity)]


def _intervals(proof):
    rows = []
    for member in proof['source_members']:
        # Candidate IDs alone are not a source identity: adjacent fitted pieces
        # can refer to the same parent path under different candidate IDs.
        path = member.get('source_observation_id') or member.get('path_id')
        low, high = member['source_index_interval']
        if (not isinstance(path, str) or not path or type(low) is not int
                or type(high) is not int or not 0 <= low < high):
            raise ValueError('Bound source path and nonempty index interval required')
        rows.append((path, low, high))
    if not rows:
        raise ValueError('Native ARC has no source intervals')
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a[0] == b[0] and max(a[1], b[1]) <= min(a[2], b[2]):
                raise ValueError('Native ARC source intervals overlap')
    return rows


def _overlap(a, b):
    return any(x[0] == y[0] and max(x[1], y[1]) <= min(x[2], y[2]) for x in a for y in b)


def _model(arc):
    return dict(center=list(arc.dxf.center), radius=float(arc.dxf.radius),
                start_angle=float(arc.dxf.start_angle), end_angle=float(arc.dxf.end_angle),
                extrusion=list(arc.dxf.extrusion))


def _member(arc, proof):
    tags = _tags(arc)
    return dict(handle=arc.dxf.handle, original_layer=arc.dxf.layer,
                tags=tags, tags_sha256=object_sha(tags), model=_model(arc),
                provenance=deepcopy(proof), provenance_sha256=object_sha(proof))


def _bound_anchors(doc):
    handles = set()
    for entity in doc.modelspace().query('DIMENSION ARC_DIMENSION LEADER MULTILEADER'):
        # Editor handle references and checked annotation JSON are independent
        # representations. Historical dimensions may carry only the latter.
        # Preserve either; this pass never rewrites existing dimension anchors.
        for tag in TagCollector.dxftags(entity):
            if tag.code == 1005:
                handles.add(str(tag.value).upper())
        has_record = entity.has_extension_dict and ANNOTATION_APPID in entity.get_extension_dict()
        if entity.has_xdata(ANNOTATION_APPID) or has_record:
            try:
                proof = annotation_provenance(entity)
                anchor = proof.get('anchor_handle')
                if anchor is not None:
                    if not isinstance(anchor, str) or not anchor:
                        raise ValueError('Invalid native annotation anchor')
                    handles.add(anchor.upper())
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError('Cannot verify native annotation anchor provenance') from error
    return handles


def _supported(ink, points):
    radius = POLICY['ink_support_radius_px']
    rounded = np.rint(points).astype(int)
    height, width = ink.shape
    result = []
    for x, y in rounded:
        if x < radius or y < radius or x >= width - radius or y >= height - radius:
            result.append(False)
        else:
            result.append(bool(ink[y-radius:y+radius+1, x-radius:x+radius+1].any()))
    return result


def _pair(a, b, pa, pb, ink, binding):
    ad, bd = a.dxf, b.dxf
    tolerance = POLICY['circle_model_tolerance_px']
    if (ad.layer != bd.layer or pa['role'] != pb['role']
            or abs(ad.radius-bd.radius) > tolerance or ad.center.distance(bd.center) > tolerance):
        return None
    if _overlap(_intervals(pa), _intervals(pb)):
        return dict(rejected='overlapping_source_intervals')
    gap = (bd.start_angle-ad.end_angle) % 360
    first = (ad.end_angle-ad.start_angle) % 360
    second = (bd.end_angle-bd.start_angle) % 360
    total = first + gap + second
    if (not 0 < math.radians(gap)*ad.radius <= POLICY['maximum_gap_length_px']
            or min(first, second) <= 0 or total >= 360-1e-7
            or not math.isclose((bd.end_angle-ad.start_angle) % 360, total, abs_tol=1e-7)):
        return None
    angles = np.radians(np.linspace(ad.end_angle, ad.end_angle+gap, POLICY['bridge_samples']))
    points = np.column_stack((ad.center.x+ad.radius*np.cos(angles),
                              ink.shape[0]-1-ad.center.y-ad.radius*np.sin(angles)))
    coverage = _supported(ink, points)
    if not all(coverage):
        return dict(rejected='unsupported_bridge')
    members = [_member(a, pa), _member(b, pb)]
    model = _model(a)
    model['end_angle'] = float(bd.end_angle)
    proof = deepcopy(pa)
    proof.update(object_id='pending', source_members=deepcopy(pa['source_members'] + pb['source_members']),
                 path_ids=list(dict.fromkeys(pa['path_ids'] + pb['path_ids'])),
                 binding=deepcopy(binding), kind='arc',
                 arc_join=dict(version=POLICY['version'], members=members,
                     fitted_circle_retained_from_handle=a.dxf.handle,
                     bridge_support_px=points.tolist(), support_all=True,
                     source_ownership='existing_intervals_only_bridge_evidence_not_new_claim',
                     geometry_owned_mask_changed=False))
    operation = dict(kind='replace_arc_pair', members=members,
                     original_handles=[a.dxf.handle, b.dxf.handle],
                     source_pixel_sha256=binding['source_pixel_sha256'], binding=deepcopy(binding),
                     replacement=dict(model=model, layer=ad.layer, provenance=proof),
                     bridge=dict(points_px=points.tolist(), length_px=math.radians(gap)*ad.radius,
                                 support=coverage, new_owned_pixels=0),
                     policy=deepcopy(POLICY))
    identity = object_sha(operation)[:24]
    operation['id'] = 'unified-arc-operation/' + identity
    proof['object_id'] = 'unified-arc/' + identity
    operation['operation_sha256'] = operation_digest(operation)
    return operation


def propose(packet, annotations, document):
    gray = packet['gray']
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('Working uint8 grayscale required')
    binding = annotations['binding']
    source_sha = array_sha(gray)
    if binding.get('source_pixel_sha256') != source_sha:
        raise ValueError('ARC page and annotation frame differ')
    before = document_digest(document)
    doc = deepcopy(document)
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1] > 0
    result = dict(schema_version=POLICY['version'], baseline_doc_sha256=before,
                  source_pixel_sha256=source_sha, source_shape=list(gray.shape),
                  binding=deepcopy(binding), policy=deepcopy(POLICY),
                  operations=[], rejections=[], geometry_owned_mask_changed=False,
                  coverage=dict(exhaustive=False, eligible_arcs=0, budget_exhausted=False))
    anchored, arcs, proofs = _bound_anchors(doc), [], {}
    for entity in doc.modelspace().query('ARC'):
        if not _visible(doc, entity) or not entity.has_xdata(APPID):
            continue
        handle = entity.dxf.handle
        try:
            proof = read_provenance(entity)
            if proof['source_sha256'] != source_sha or proof['kind'] != 'arc':
                raise ValueError('Foreign native source frame')
            _intervals(proof)
            if handle in anchored or entity.get_reactors():
                raise ValueError('Existing native dimension anchors this ARC')
            if (entity.dxf.radius < POLICY['minimum_radius_px']
                    or not np.isfinite(list(entity.dxf.center)+[entity.dxf.radius,
                        entity.dxf.start_angle, entity.dxf.end_angle]).all()
                    or tuple(entity.dxf.extrusion) != (0., 0., 1.) or entity.dxf.center.z != 0):
                raise ValueError('Unsupported native ARC model')
            if proof.get('units') != 'working_pixels_unitless' or 'role' not in proof:
                raise ValueError('Native ARC role or units absent')
            arcs.append(entity)
            proofs[handle] = proof
        except (ValueError, KeyError, TypeError) as error:
            result['rejections'].append(dict(handles=[handle], reason=str(error)))
    result['coverage']['eligible_arcs'] = len(arcs)
    if len(arcs) > POLICY['maximum_arcs']:
        result['coverage']['budget_exhausted'] = True
        return result
    pairs = []
    for a in arcs:
        for b in arcs:
            if a is b:
                continue
            operation = _pair(a, b, proofs[a.dxf.handle], proofs[b.dxf.handle], ink, binding)
            if operation is None:
                continue
            if 'rejected' in operation:
                result['rejections'].append(dict(handles=[a.dxf.handle,b.dxf.handle], reason=operation['rejected']))
            else:
                pairs.append(operation)
    # A vertex appearing twice is a competing branch or a chain whose whole
    # ownership was not proved. Withhold the entire incident set; never greedy.
    participation = Counter(h for row in pairs for h in row['original_handles'])
    for operation in pairs:
        handles = operation['original_handles']
        if any(participation[h] != 1 for h in handles):
            result['rejections'].append(dict(handles=handles, reason='ambiguous_arc_join'))
        else:
            result['operations'].append(operation)
    if document_digest(document) != before:
        raise ValueError('ARC proposal mutated the input document')
    return result


def apply_checked(doc, gray, result):
    """Apply on the finalizer's private doc, before any other native edits."""
    if (result['baseline_doc_sha256'] != document_digest(doc)
            or result['source_pixel_sha256'] != array_sha(gray)
            or result['source_shape'] != list(gray.shape) or result['policy'] != POLICY):
        raise ValueError('Stale ARC document, frame or policy')
    again = propose(dict(gray=gray), dict(binding=result['binding']), doc)
    if again['operations'] != result['operations']:
        raise ValueError('ARC operations differ from verified source proposals')
    if any(operation_digest(op) != op['operation_sha256'] for op in result['operations']):
        raise ValueError('ARC operation digest differs')
    if ARCHIVE_LAYER in doc.layers:
        layer = doc.layers.get(ARCHIVE_LAYER)
        if not layer.is_off() or layer.dxf.get('plot', 1):
            raise ValueError('ARC archive layer must be hidden and nonplotting')
    elif result['operations']:
        doc.layers.new(ARCHIVE_LAYER, dxfattribs={'plot': 0}).off()
    archived, ledger, handle_map = [], [], {}
    for operation in result['operations']:
        replacement = operation['replacement']
        first = doc.entitydb[operation['original_handles'][0]]
        attrs = {key: first.dxf.get(key) for key in ('color','true_color','lineweight','linetype','ltscale','transparency')
                 if first.dxf.hasattr(key)}
        attrs['layer'] = replacement['layer']
        model = replacement['model']
        entity = doc.modelspace().add_arc(model['center'], model['radius'], model['start_angle'], model['end_angle'],
                                          dxfattribs=attrs)
        proof = deepcopy(replacement['provenance'])
        _provenance(entity, dict(proof, id=proof['object_id']), result['source_pixel_sha256'])
        _record(entity, proof)
        for member in operation['members']:
            original = doc.entitydb[member['handle']]
            original.dxf.layer = ARCHIVE_LAYER
            archived.append(dict(handle=member['handle'], original_layer=member['original_layer'], new_layer=ARCHIVE_LAYER))
            handle_map[member['handle']] = entity.dxf.handle
        ledger.append(dict(operation_id=operation['id'], operation_sha256=operation['operation_sha256'],
                           handle=entity.dxf.handle, original_handles=operation['original_handles'],
                           provenance=proof, provenance_sha256=object_sha(proof),
                           new_owned_pixels=0, fitted_circle_refitted=False))
    return dict(ledger=ledger, archived=archived, archived_handles=[row['handle'] for row in archived],
                handle_map=handle_map, geometry_owned_mask_changed=False, new_owned_pixels=0)
