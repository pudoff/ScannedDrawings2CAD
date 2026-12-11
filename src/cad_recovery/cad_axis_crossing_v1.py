"""Assemble observed dash-dot axes across contacts without owning the contact.

A junction may bend the few source pixels at a stroke endpoint. Refitting all
junction fragments together changes a previously measured straight stroke.
This receiver keeps the existing LINE model of a clean stroke fixed, measures
the complete original ink pattern, and transfers only collinear LINE owners.
Foreign and ambiguous contact fragments remain byte-for-byte unchanged.
"""
from collections import Counter
from copy import deepcopy
import math

import cv2
import numpy as np

from .cad_axis_pattern_v4 import _edges, _measure, _partition
from .grid_role_revision_v1 import sha
from .part_admission_v1 import object_sha

POLICY = dict(version='cad-axis-crossing/1.0', maximum_objects=16384,
              maximum_pair_checks=262144, maximum_axes=32,
              max_error_px=2., p95_error_px=1.25, angle_deg=8.,
              minimum_strokes=5, minimum_seed_length_px=8.,
              contact_owners='retained_outside_axis', pixel_roles_modified=False)


def _clean_lines(objects, roles):
    result = []
    for index, obj in enumerate(objects):
        if obj['kind'] != 'line' or obj.get('axis_pattern_evidence') or obj.get('axis_review'):
            continue
        points = np.asarray(obj['support_points'], float)
        ends = np.asarray(obj['points_px'], float)
        if len(points) < 3 or ends.shape != (2, 2):
            continue
        if not np.isfinite(points).all() or not np.isfinite(ends).all():
            raise ValueError('Finite source LINE required')
        labels = roles[points[:, 1].astype(int), points[:, 0].astype(int)]
        if set(map(int, labels)) & (set(range(1, 10)) - {5}):
            continue
        delta = ends[1]-ends[0]
        length = float(np.linalg.norm(delta))
        if length < 2:
            continue
        unit = delta/length
        if unit[np.argmax(abs(unit))] < 0:
            unit = -unit
        origin = ends.mean(0)
        error = abs((points-origin) @ np.array([-unit[1], unit[0]]))
        if error.max() > 2 or np.percentile(error, 95) > 1.25:
            continue
        result.append(dict(index=index, points=points, origin=origin, unit=unit, length=length))
    return result


def _cluster(group, origin, unit, seed):
    spans = sorted((float(((c['points']-origin)@unit).min()),
                    float(((c['points']-origin)@unit).max()), c['index'], c) for c in group)
    gaps = []; end = spans[0][1]
    for low, high, _, _ in spans[1:]:
        if low > end:
            gaps.append(low-end)
        end = max(end, high)
    if len(gaps) < 4:
        return group
    q1, q3 = np.quantile(gaps, [.25, .75])
    limit = float(q3+1.5*(q3-q1)+4.)
    clusters = [[]]; end = spans[0][1]
    for low, high, _, item in spans:
        if clusters[-1] and low-end > limit:
            clusters.append([])
        clusters[-1].append(item)
        end = max(end, high) if len(clusters[-1]) > 1 else high
    return next(c for c in clusters if any(x['index'] == seed for x in c))


def _contacts(objects, selected, origin, unit, low, high):
    """Record real foreign source near the corridor, never inferred white gaps."""
    normal = np.array([-unit[1], unit[0]])
    result = []
    for index, obj in enumerate(objects):
        if index in selected:
            continue
        points = np.asarray(obj['support_points'], float)
        along = (points-origin) @ unit
        across = (points-origin) @ normal
        near = (abs(across) <= 3.) & (along >= low) & (along <= high)
        if not near.any():
            continue
        # A retained object must depart from the strip, or be an ambiguous
        # small junction whose tangent is not independently determined.
        if np.max(abs(across)) <= 3. and np.ptp(along) > 6.:
            continue
        result.append(dict(object_id=obj['id'], interval_px=[float(along[near].min()), float(along[near].max())],
                           source_members=deepcopy(obj['source_members']), retained_outside_this_axis=True))
    return result


def _blocked(origin, unit, evidence, heads, gray, roles, protected, text_protection):
    low, high = evidence['lo'], evidence['hi']
    for head in heads:
        polygon = np.asarray(head.get('polygon_px', []), float)
        direction = np.asarray(head.get('direction', [0, 0]), float)
        if polygon.shape != (3, 2) or direction.shape != (2,) or not np.isfinite(polygon).all() or not np.isfinite(direction).all():
            continue
        length = np.linalg.norm(direction)
        if length == 0 or abs(float(direction @ unit)/length) < math.cos(math.radians(20)):
            continue
        along = (polygon-origin) @ unit
        normal = polygon-origin-along[:, None]*unit
        if along.max() >= low-2 and along.min() <= high+2 and np.linalg.norm(normal, axis=1).min() <= 3:
            return True
    blocked = roles == 6
    for mask in (protected, text_protection):
        if mask is not None:
            blocked = blocked | mask
    points = np.rint(origin+np.arange(low, high+.01, .5)[:, None]*unit).astype(int)
    return bool(blocked[points[:, 1], points[:, 0]].any())


def apply(assembly, gray, roles, geometry, heads=(), *, protected=None, text_protection=None):
    """Add only newly qualified axes; existing CENTER/ARC/CIRCLE objects are immutable."""
    if assembly.get('source_sha256') != sha(gray) or roles.shape != gray.shape or roles.dtype != np.uint8:
        raise ValueError('Crossing axis receiver requires the bound source and roles')
    for mask in (protected, text_protection):
        if mask is not None and (mask.shape != gray.shape or mask.dtype != bool):
            raise ValueError('Aligned boolean protection required')
    if len(assembly['objects']) > POLICY['maximum_objects']:
        raise ValueError('Crossing axis input capacity')
    result = deepcopy(assembly)
    audit = dict(policy=deepcopy(POLICY), accepted=[], evaluated_seeds=0, pair_checks=0,
                 complete=True, rejected=Counter())
    result['axis_crossing'] = audit
    if not assembly.get('search_complete', True):
        audit.update(complete=False, reason='input_assembly_incomplete')
        return result
    objects = result['objects']; before = _edges(objects)
    lookup = {g['id']: g for g in geometry}
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    support = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    lines = _clean_lines(objects, roles)
    used = set(); additions = []
    for seed in sorted(lines, key=lambda c: (-c['length'], c['index'])):
        if seed['index'] in used or seed['length'] < POLICY['minimum_seed_length_px']:
            continue
        audit['evaluated_seeds'] += 1
        origin, unit = seed['origin'], seed['unit']
        normal = np.array([-unit[1], unit[0]])
        group = []
        for item in lines:
            audit['pair_checks'] += 1
            if audit['pair_checks'] > POLICY['maximum_pair_checks']:
                audit.update(complete=False, reason='pair_budget')
                break
            if item['index'] in used or abs(float(item['unit'] @ unit)) < math.cos(math.radians(8)):
                continue
            errors = abs((item['points']-origin) @ normal)
            if errors.max() <= 2 and np.percentile(errors, 95) <= 1.25:
                group.append(item)
        if not audit['complete']:
            break
        if len(group) < POLICY['minimum_strokes']:
            audit['rejected']['insufficient_clean_lines'] += 1
            continue
        group = _cluster(group, origin, unit, seed['index'])
        if len(group) < POLICY['minimum_strokes']:
            continue
        points = np.concatenate([c['points'] for c in group])
        along = (points-origin) @ unit
        evidence = _measure(ink, origin, unit, float(along.min()), float(along.max()), 1.)
        if evidence is None:
            audit['rejected']['unchanged_pattern_measure'] += 1
            continue
        # A cropped middle section is not proof of the independent axis ends.
        # This receiver never invents a whole-axis claim by shortening the
        # observed collinear extent to improve native A-alignment.
        if max(abs(evidence['lo']-along.min()), abs(evidence['hi']-along.max())) > 2:
            audit['rejected']['axis_end_not_independently_observed'] += 1
            continue
        # A shallow angle error can fit one half of a long axis. Nearby aligned
        # source beyond either end makes that endpoint ambiguous, even when
        # the source is just outside the stricter acceptance corridor. This is
        # a veto only: it never enlarges the accepted fit or source ownership.
        continuation = False
        group_indices = {c['index'] for c in group}
        for item in lines:
            if item['index'] in group_indices or item['index'] in used or abs(float(item['unit'] @ unit)) < math.cos(math.radians(8)):
                continue
            t = (item['points']-origin) @ unit
            d = abs((item['points']-origin) @ normal)
            outside = t.max() < evidence['lo']-2 or t.min() > evidence['hi']+2
            gap = max(evidence['lo']-t.max(), t.min()-evidence['hi'])
            if outside and gap <= evidence['period_px'] and d.max() <= 3:
                continuation = True
                break
        if continuation:
            audit['rejected']['nearby_unowned_axis_continuation'] += 1
            continue
        if _blocked(origin, unit, evidence, heads, gray, roles, protected, text_protection):
            audit['rejected']['head_or_text_protection'] += 1
            continue
        indices = [c['index'] for c in group]
        contacts = _contacts(objects, set(indices), origin, unit, evidence['lo'], evidence['hi'])
        if not contacts:
            audit['rejected']['no_observed_contact'] += 1
            continue
        split = _partition(objects, indices, origin, unit, evidence, lookup, support)
        if split is None:
            audit['rejected']['ownership_partition'] += 1
            continue
        members, points, ends, errors, remainders = split
        # Every transferred source point must belong to a real native dash.
        positions = (points-origin) @ unit
        run_error = np.min([np.maximum(np.maximum(a-positions, positions-b), 0.)
                            for a, b in evidence['A_aligned_runs']], axis=0)
        if run_error.max() > 2:
            audit['rejected']['source_outside_native_dashes'] += 1
            continue
        evidence.update(crossing_receiver=POLICY['version'], fixed_source_model_id=objects[seed['index']]['id'],
                        retained_contact_owners=contacts, source_points_refitted=False,
                        transferred_source_to_dash_max_px=float(run_error.max()))
        identity = 'axis-crossing/'+object_sha(dict(source=sha(gray), members=members, pattern=evidence))[:24]
        axis = dict(objects[indices[0]], id=identity, kind='line', role=5,
                    points_px=ends.tolist(), support_points=points.tolist(), source_members=members,
                    path_ids=list(dict.fromkeys(m['path_id'] for m in members)),
                    linetype_pattern_px=evidence['pattern_px'], axis_pattern_evidence=evidence,
                    fit_max_px=float(errors.max()), fit_p95_px=float(np.percentile(errors, 95)),
                    status='automatic_axis_pattern_draft', semantic_ownership_confirmed=False)
        additions.extend([axis, *remainders]); used.update(indices); audit['accepted'].append(identity)
        if len(audit['accepted']) >= POLICY['maximum_axes']:
            audit.update(complete=False, reason='axis_budget')
            break
    audit['rejected'] = dict(audit['rejected'])
    if not audit['complete']:
        audit['discarded_provisional_axes'] = audit['accepted']; audit['accepted'] = []
        return result
    result['objects'] = [obj for i, obj in enumerate(objects) if i not in used]+additions
    if _edges(result['objects']) != before:
        raise ValueError('Crossing axis changed source edge ownership')
    result.update(object_count=len(result['objects']), kind_counts=dict(Counter(o['kind'] for o in result['objects'])))
    return result
