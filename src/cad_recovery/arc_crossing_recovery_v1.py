"""Recover a short observed ARC gap only at a two-sided source crossing.

Equal fitted circles and UNKNOWN roles do not prove a common semantic owner.
The additional evidence here is a transverse straight stroke continuing on
both sides of the gap. A contour ending at another ARC is a T junction and
must remain separate, even when both fitted circles are exactly identical.
Source pixels, fitted circles and unrelated entities are never changed.
"""
from copy import deepcopy
import math

import cv2
import numpy as np

from . import unified_arc_candidates_v1 as base


POLICY = dict(version='arc-crossing-recovery/1.0',
              maximum_crossing_distance_px=2., minimum_transverse_sine=.5,
              crossing_inner_distance_px=6., crossing_outer_distance_px=12.,
              crossing_sample_step_px=1., all_crossing_samples_required=True,
              maximum_crossing_direction_degrees=10.,
              source_ownership_changed=False, semantic_role_confirmed=False,
              physical_units_confirmed=False)
ARCHIVE_LAYER = 'ARC_CROSSING_SOURCE_REVIEW'


def _cross(a, b):
    return float(a[0]*b[1]-a[1]*b[0])


def _lines(document):
    rows = []
    for entity in document.modelspace().query('LINE'):
        if not base._visible(document, entity):
            continue
        start = np.asarray(entity.dxf.start, float)[:2]
        end = np.asarray(entity.dxf.end, float)[:2]
        length = float(np.linalg.norm(end-start))
        if length < POLICY['crossing_outer_distance_px']:
            continue
        if not np.isfinite(np.r_[start, end]).all():
            continue
        rows.append((entity, start, end, (end-start)/length, length))
    return rows


def _crossing(operation, document, ink):
    points = np.asarray(operation['bridge']['points_px'], float)
    middle = points.mean(axis=0)
    middle[1] = ink.shape[0]-1-middle[1]
    center = np.asarray(operation['replacement']['model']['center'], float)[:2]
    radius = operation['replacement']['model']['radius']
    radial = (middle-center)/radius
    distances = np.arange(POLICY['crossing_inner_distance_px'],
                          POLICY['crossing_outer_distance_px']+1e-8,
                          POLICY['crossing_sample_step_px'])
    offsets = np.r_[-distances[::-1], distances]
    nearby, supported = [], []
    for entity, start, end, direction, length in _lines(document):
        delta = middle-start
        along = float(np.dot(delta, direction))
        distance = abs(_cross(direction, delta))
        tolerance = POLICY['maximum_crossing_distance_px']
        if distance > tolerance or along < -tolerance or along > length+tolerance:
            continue
        nearby.append((entity, start, end, direction, length))
        transverse = abs(float(np.dot(direction, radial)))
        if transverse < POLICY['minimum_transverse_sine']:
            continue
        projected = start+along*direction
        sample = projected[None, :]+offsets[:, None]*direction[None, :]
        sample[:, 1] = ink.shape[0]-1-sample[:, 1]
        coverage = base._supported(ink, sample)
        if not all(coverage):
            continue
        supported.append(dict(handle=entity.dxf.handle,
                              direction_cad=direction.tolist(),
                              line_tags_sha256=base.object_sha(base._tags(entity)),
                              distance_px=distance, transverse_sine=transverse,
                              samples_px=sample.tolist(), support=coverage))
    if not supported:
        return None, 'two_sided_transverse_source_crossing_missing'
    # A branch ending at this location can mark a contour boundary. A second
    # direction is not absorbed merely because one valid crossing also exists.
    reference = np.asarray(supported[0]['direction_cad'])
    cosine = math.cos(math.radians(POLICY['maximum_crossing_direction_degrees']))
    if any(abs(float(np.dot(reference, row['direction_cad']))) < cosine
           for row in supported):
        return None, 'multiple_crossing_directions'
    for entity, start, end, direction, _ in nearby:
        if abs(float(np.dot(reference, direction))) >= cosine:
            continue
        if min(np.linalg.norm(start-middle), np.linalg.norm(end-middle)) <= tolerance:
            return None, 'foreign_endpoint_at_arc_gap'
    return dict(crossing_lines=supported, two_sided_source_support=True,
                semantic_role_confirmed=False,
                boundary_rule='short_gap_at_observed_transverse_crossing'), None


def propose(packet, annotations, document):
    """Return source-bound proposals, without changing the packet or DXF."""
    result = base.propose(packet, annotations, document)
    result['schema_version'] = POLICY['version']
    result['base_policy'] = result['policy']
    result['policy'] = deepcopy(POLICY)
    ink = cv2.threshold(packet['gray'], 0, 255,
                        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1] > 0
    accepted = []
    for operation in result['operations']:
        originals = [document.entitydb[h] for h in operation['original_handles']]
        style_keys = ('color', 'true_color', 'lineweight', 'linetype', 'ltscale', 'transparency')
        if any(originals[0].dxf.get(key) != originals[1].dxf.get(key) for key in style_keys):
            result['rejections'].append(dict(handles=operation['original_handles'],
                                             reason='arc_display_styles_differ'))
            continue
        evidence, reason = _crossing(operation, document, ink)
        if reason:
            result['rejections'].append(dict(handles=operation['original_handles'], reason=reason))
            continue
        operation['crossing_evidence'] = evidence
        operation['replacement']['provenance']['arc_crossing_recovery'] = deepcopy(evidence)
        operation['replacement']['provenance']['arc_crossing_recovery']['policy'] = deepcopy(POLICY)
        operation['operation_sha256'] = base.operation_digest(operation)
        accepted.append(operation)
    result['operations'] = accepted
    return result


def apply_checked(document, gray, result):
    """Apply on a private pre-compaction DXF after verifying every proposal."""
    if (result['baseline_doc_sha256'] != base.document_digest(document)
            or result['source_pixel_sha256'] != base.array_sha(gray)
            or result['source_shape'] != list(gray.shape)
            or result['policy'] != POLICY or result['base_policy'] != base.POLICY):
        raise ValueError('Stale ARC crossing document, frame or policy')
    again = propose(dict(gray=gray), dict(binding=result['binding']), document)
    if again != result:
        raise ValueError('ARC crossing evidence differs from verified source proposals')
    if ARCHIVE_LAYER in document.layers:
        layer = document.layers.get(ARCHIVE_LAYER)
        if not layer.is_off() or layer.dxf.get('plot', 1):
            raise ValueError('ARC archive layer must be hidden and nonplotting')
    elif result['operations']:
        document.layers.new(ARCHIVE_LAYER, dxfattribs={'plot': 0}).off()
    archived, ledger, handle_map = [], [], {}
    for operation in result['operations']:
        replacement = operation['replacement']
        first = document.entitydb[operation['original_handles'][0]]
        attrs = {key: first.dxf.get(key) for key in
                 ('color', 'true_color', 'lineweight', 'linetype', 'ltscale', 'transparency')
                 if first.dxf.hasattr(key)}
        attrs['layer'] = replacement['layer']
        model = replacement['model']
        entity = document.modelspace().add_arc(model['center'], model['radius'],
                     model['start_angle'], model['end_angle'], dxfattribs=attrs)
        proof = deepcopy(replacement['provenance'])
        base._provenance(entity, dict(proof, id=proof['object_id']), result['source_pixel_sha256'])
        base._record(entity, proof)
        for member in operation['members']:
            original = document.entitydb[member['handle']]
            original.dxf.layer = ARCHIVE_LAYER
            archived.append(dict(handle=member['handle'], original_layer=member['original_layer'],
                                 new_layer=ARCHIVE_LAYER))
            handle_map[member['handle']] = entity.dxf.handle
        ledger.append(dict(operation_id=operation['id'], handle=entity.dxf.handle,
                           operation_sha256=operation['operation_sha256'],
                           original_handles=operation['original_handles'],
                           crossing_evidence=deepcopy(operation['crossing_evidence']),
                           new_owned_pixels=0, fitted_circle_refitted=False))
    return dict(ledger=ledger, archived=archived,
                archived_handles=[row['handle'] for row in archived], handle_map=handle_map,
                geometry_owned_mask_changed=False, new_owned_pixels=0)
