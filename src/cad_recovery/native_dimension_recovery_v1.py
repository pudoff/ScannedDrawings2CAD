"""Reconstruct native dimensions from observed arrow geometry and OCR."""
from collections import Counter
from itertools import combinations
import math
import re
from pathlib import Path

import cv2
import ezdxf
import numpy as np

from .annotation_style_v1 import render_review_dxf
from .cad_editor_geometry_v1 import dimension, fields, paths, DIM_SOURCE_APPID
from .cad_line_export_v3 import _record
from .cad_object_export_v2 import APPID as OBJECT_APPID, read_provenance
from .dataset_layout_v1 import digest, encoded
from .experimental_export_v1 import _solids
from .native_annotation_export_v1 import APPID as ANNOTATION_APPID, attach, provenance
from .native_annotation_plan_v1 import polygon_mask


LINEAR_LABEL = re.compile(r'(\d{1,4}(?:[.,]\d{1,3})?)(\*?)')
ANGLE_LABEL = re.compile(r'(\d{1,3}(?:[.,]\d{1,2})?)\s*[°º]?')
RADIAL_LABEL = re.compile(r'([RРØ⌀∅øΦφФфD]?)\s*(\d{1,4}(?:[.,]\d{1,3})?)(\*?)')
ANNOTATION_SOURCE = 'ANNOTATION_SOURCE_REVIEW'


def norm(v):
    return float(np.linalg.norm(v))


def unit(v):
    length = norm(v)
    return v / length if length > 1e-8 else np.zeros(2)


def perpendicular(v):
    return np.array([-v[1], v[0]])


def local_coverage(ink, points, radius=1):
    h, w = ink.shape
    x, y = np.rint(points).astype(int).T
    valid = (radius <= x) & (x < w-radius) & (radius <= y) & (y < h-radius)
    x, y = x.clip(radius, w-radius-1), y.clip(radius, h-radius-1)
    return valid & np.logical_or.reduce([ink[y+dy, x+dx] for dy in range(-radius, radius+1)
                                         for dx in range(-radius, radius+1)])


def segment(a, b):
    return np.linspace(a, b, max(2, int(math.ceil(norm(b-a))) + 1))


def circle_walk(center, a, b):
    u, v = a-center, b-center
    angle = math.atan2(u[1], u[0])
    sweep = (math.atan2(v[1], v[0]) - angle + math.pi) % math.tau - math.pi
    radius = (norm(u) + norm(v)) / 2
    angles = np.linspace(angle, angle+sweep, max(2, math.ceil(abs(sweep)*radius)+1))
    return center + radius*np.column_stack((np.cos(angles), np.sin(angles))), abs(math.degrees(sweep))


def extension(ink, tip, direction, maximum, head_length):
    """Follow a perpendicular stroke up to a source gap, past the arrowhead."""
    best = None
    for sign in (-1, 1):
        steps = np.arange(2, maximum+1)
        points = tip + steps[:, None]*direction*sign
        columns = local_coverage(ink, points)
        gaps = np.flatnonzero(np.convolve(~columns, np.ones(5, int), mode='valid') == 5)
        end = int(gaps[0]) if len(gaps) else len(columns)
        cross = perpendicular(direction)
        branch = np.logical_or(local_coverage(ink, points+cross*5), local_coverage(ink, points-cross*5))
        contacts = np.flatnonzero(branch[:end] & (steps[:end] > max(10, head_length*.5)))
        if contacts.size:
            end = min(end, int(contacts[0])+1)
        if end < 7 or columns[:end].mean() < .85 or end == len(columns):
            continue
        if best is None or end > best[0]:
            best = end, points[end-1]
    return None if best is None else best[1]


def text_observations(lines):
    for row in lines:
        raw = row['raw'].strip()
        if not raw or len(raw) > 16:
            continue
        points = np.asarray(row['polygon_px'], float)
        a, b = points[1]-points[0], points[3]-points[0]
        yield dict(id=row['id'], text=raw, center=points.mean(0), polygon=points,
                   height=min(norm(a), norm(b)))


def arrow_observations(heads, ink, *, minimum_fill=.7):
    for row in heads[:128]:
        tip = np.asarray(row['tip_px'], float)
        polygon = np.asarray(row['polygon_px'], float)
        direction = unit(np.asarray(row['direction'], float))
        if polygon.shape != (3, 2) or not np.isfinite(polygon).all():
            continue
        length = norm(tip-polygon[1:].mean(0))
        if not 4 <= length <= 80 or not .9 <= norm(direction) <= 1.1:
            continue
        # Sample the inside of the triangle. Antialiased edges and merged
        # apex pixels are allowed, but a pair of thin strokes is insufficient.
        center = polygon.mean(0)
        inner = center + .65*(polygon-center)
        x, y, w, h = cv2.boundingRect(np.rint(inner).astype(np.int32))
        if x < 0 or y < 0 or x+w > ink.shape[1] or y+h > ink.shape[0]:
            continue
        region = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(region, np.rint(inner-[x, y]).astype(np.int32), 1)
        if ink[y:y+h, x:x+w][region > 0].mean() < minimum_fill:
            continue
        yield dict(id=row['id'], tip=tip, direction=direction, polygon=polygon, length=length)


def linear_candidate(ink, a, b, labels):
    p, q = a['tip'], b['tip']
    u = unit(q-p)
    n = perpendicular(u)
    length = norm(q-p)
    if length < 1.65*max(a['length'], b['length']) or min(-a['direction'] @ u, b['direction'] @ u) < .96:
        return None
    shaft = segment(p, q)
    if local_coverage(ink, shaft).mean() < .80:
        return None
    limit = min(420, max(36, math.ceil(2.5*length)))
    feet = [extension(ink, head['tip'], n, limit, head['length']) for head in (a, b)]
    if any(foot is None for foot in feet) or (feet[0]-p) @ n * ((feet[1]-q) @ n) <= 0:
        return None
    matches = []
    for label in labels:
        parsed = LINEAR_LABEL.fullmatch(label['text'])
        if not parsed:
            continue
        delta = label['center']-(p+q)/2
        distance = abs(delta @ n)
        if abs(delta @ u) <= .34*length and 2 <= distance <= min(70, 1.65*label['height']):
            matches.append((distance + .15*abs(delta @ u), label, parsed))
    if not matches:
        return None
    error, label, parsed = min(matches, key=lambda match: match[0])
    return dict(kind='linear', anchors=feet, position=(p+q)/2, label=label, text=label['text'],
                paths=[shaft, segment(p, feet[0]), segment(q, feet[1])], error=error/length,
                angle=-math.degrees(math.atan2(u[1], u[0])),
                px_per_label=length/max(1e-8, float(parsed[1].replace(',', '.'))))


def angular_candidate(ink, a, b, labels, curves):
    p, q = a['tip'], b['tip']
    u, v = a['direction'], b['direction']
    if abs(float(u @ v)) > .96 or norm(p-q) < 3*max(a['length'], b['length']):
        return None
    estimated = np.linalg.solve(np.array([u, v]), np.array([u @ p, v @ q]))
    midpoint, normal = (p+q)/2, perpendicular(unit(q-p))
    offset = (estimated-midpoint) @ normal
    centers = [midpoint+normal*value for value in (offset, offset-6, offset+6, offset-12, offset+12)]
    estimated_sweep = abs(2*math.degrees(math.atan2(norm(q-p)/2, abs(offset))))
    for label in labels:
        match = ANGLE_LABEL.fullmatch(label['text'])
        if not match or norm(label['center']-midpoint) > .6*norm(q-p):
            continue
        degrees = float(match[1].replace(',', '.'))
        if 15 <= degrees <= 160 and abs(degrees-estimated_sweep) <= 8:
            exact = math.copysign(norm(q-p)/(2*math.tan(math.radians(degrees)/2)), offset)
            centers.append(midpoint+normal*exact)
    for _, center, _, _ in curves:
        if norm(center-estimated) < max(14, .055*norm(p-estimated)):
            exact = midpoint+normal*((center-midpoint) @ normal)
            if not any(norm(previous-exact) < .75 for previous in centers):
                centers.append(exact)
    best = None
    for center in centers:
        radius = norm(p-center)
        if radius < 3*max(a['length'], b['length']) or radius > 4*max(ink.shape):
            continue
        shaft, sweep = circle_walk(center, p, q)
        if not 15 <= sweep <= 160:
            continue
        if u @ unit(shaft[1]-shaft[0]) > -.90 or v @ unit(shaft[-1]-shaft[-2]) < .90:
            continue
        coverage = local_coverage(ink, shaft, radius=2).mean()
        if coverage < .76:
            continue
        for label in labels:
            parsed = ANGLE_LABEL.fullmatch(label['text'])
            if not parsed or abs(float(parsed[1].replace(',', '.'))-sweep) > 4:
                continue
            distance = np.linalg.norm(shaft-label['center'], axis=1)
            position = int(distance.argmin())
            fraction = position/(len(shaft)-1)
            if not .13 <= fraction <= .87 or distance[position] > min(70, 2*label['height']):
                continue
            error = float(distance[position]/radius + (1-coverage)*.35 +
                          .018*abs(float(parsed[1].replace(',', '.'))-sweep))
            if best is None or error < best['error']:
                best = dict(kind='angular', anchors=[center, p, q], position=shaft[len(shaft)//2],
                            label=label, text=parsed[1]+'°', paths=[shaft], error=error)
    return best


def radial_candidate(ink, a, b, labels, curves, scale):
    p, q = a['tip'], b['tip']
    direction = unit(q-p)
    length = norm(q-p)
    if length < 4*max(a['length'], b['length']) or min(a['direction'] @ direction, -b['direction'] @ direction) < .965:
        return None
    center = (p+q)/2
    matches = [curve for curve in curves if norm(curve[1]-center) <= max(3, length*.012)
               and abs(curve[2]-length/2) <= max(3, length*.012)]
    if not matches:
        return None
    shaft = segment(p, q)
    if local_coverage(ink, shaft).mean() < .84:
        return None
    best = None
    for label in labels:
        parsed = RADIAL_LABEL.fullmatch(label['text'])
        if not parsed or parsed[1] in ('R', 'Р'):
            continue
        # Labels usually sit on a shelf outside one head. A missing diameter
        # sign is accepted only with an independent, consistent linear scale.
        side = 1 if (label['center']-center) @ direction >= 0 else -1
        tip = q if side > 0 else p
        delta = label['center']-tip
        distance = norm(delta)
        if not 5 <= delta @ direction*side <= max(94, length*.30) or distance > max(110, length*.34):
            continue
        value = float(parsed[2].replace(',', '.'))
        if not parsed[1] and (scale is None or abs(value*scale-length) > .06*length):
            continue
        if scale is not None and abs(value*scale-length) > .15*length:
            continue
        supported = [curve for curve in matches if curve_contains(curve, tip)]
        if not supported:
            continue
        error = distance / length
        if best is None or error < best['error']:
            anchor_handle, arc_center, radius, _ = min(
                supported, key=lambda c: norm(c[1]-center)+abs(c[2]-length/2))
            radial = unit(tip-arc_center)
            best = dict(kind='diameter', anchors=[arc_center, arc_center+radial*radius],
                        position=arc_center+radial*max(radius+8, (label['center']-arc_center) @ radial),
                        label=label, text=re.sub(r'^0+(?=\d)', '', parsed[2])+parsed[3],
                        paths=[shaft], error=error, anchor_handle=anchor_handle)
    return best


def curve_contains(curve, tip):
    _, center, radius, sector = curve
    if sector is None:
        return True
    start, end = sector
    delta = tip-center
    angle = math.degrees(math.atan2(-delta[1], delta[0]))
    slack = math.degrees(2.5/radius)
    return (angle-start+slack) % 360 <= (end-start) % 360 + 2*slack


def radius_candidates(ink, heads, labels, curves, scale):
    for head in heads:
        tip, direction = head['tip'], head['direction']
        for curve in curves:
            handle, center, radius, _ = curve
            radial = unit(tip-center)
            if abs(norm(tip-center)-radius) > max(2.5, .012*radius) or abs(radial @ direction) < .97:
                continue
            if not curve_contains(curve, tip):
                continue
            for label in labels:
                parsed = RADIAL_LABEL.fullmatch(label['text'])
                if not parsed or parsed[1] not in ('R', 'Р'):
                    continue
                distance = norm(label['center']-tip)
                tail = (tip-label['center']) @ direction
                if not 1.2*head['length'] < tail < max(100, radius*.8) or distance > 1.6*tail:
                    continue
                value = float(parsed[2].replace(',', '.'))
                if scale and abs(value*scale-radius) > .15*radius:
                    continue
                shaft = segment(tip, tip-direction*max(head['length']*1.6, tail*.66))
                if local_coverage(ink, shaft).mean() < .8:
                    continue
                yield dict(kind='radius', anchors=[center, center+radial*radius],
                           position=tip-direction*tail, label=label, text=parsed[2]+parsed[3],
                           paths=[shaft], error=distance/max(radius, 1), anchor_handle=handle, heads=[head])


def owned_observations(doc, annotations):
    """Reserve source evidence already represented by a native annotation.

    Read checked provenance from the actual DXF, not only the preceding pass's
    OCR list: a local OCR crop has no global OCR ID, and a leader can already
    own a head without owning any text. Layer visibility does not relinquish
    that ownership. Unannotated CAD entities do not claim unrelated source IDs.
    """
    used_heads = set(annotations.get('consumed_head_ids', ()))
    used_labels = set(annotations.get('consumed_ocr_line_ids', ()))
    polygons = []
    for entity in doc.modelspace().query('DIMENSION ARC_DIMENSION LEADER MULTILEADER'):
        if not entity.has_xdata(ANNOTATION_APPID):
            continue
        record = provenance(entity)
        if ('binding' in annotations and 'binding' in record
                and annotations['binding'] != record['binding']):
            raise ValueError('Existing annotation ownership differs from source binding')
        used_heads.update(record.get('head_ids', ()))
        used_labels.update(record.get('ocr_line_ids', ()))
        polygon = record.get('label_polygon_px')
        if polygon is None:
            polygon = record.get('local_ocr', {}).get('polygon_px')
        if polygon is not None:
            polygons.append(np.asarray(polygon, dtype=np.float32))
    polygons.extend(np.asarray(row['polygon_px'], dtype=np.float32)
                    for row in annotations['lines'] if row['id'] in used_labels)
    return used_heads, used_labels, polygons


def overlaps_owned_label(polygon, owned):
    """Reject reuse of an already represented text region, including new IDs.

    Positive area overlap is ambiguous ownership; merely touching OCR box
    boundaries is not. Convex source OCR boxes avoid full-page mask allocation.
    """
    polygon = np.asarray(polygon, dtype=np.float32)
    return any(cv2.intersectConvexConvex(polygon, other)[0] > 0 for other in owned)


def nonoverlapping(proposals, used_heads, used_labels, used_polygons=None):
    for proposal in sorted(proposals, key=lambda row: row['error']):
        ids = {head['id'] for head in proposal['heads']}
        label = proposal['label']['id']
        polygon = proposal['label']['polygon']
        if (ids & used_heads or label in used_labels
                or (used_polygons is not None and overlaps_owned_label(polygon, used_polygons))):
            continue
        used_heads.update(ids)
        used_labels.add(label)
        if used_polygons is not None:
            used_polygons.append(np.asarray(polygon, dtype=np.float32))
        yield proposal


def candidates(ink, annotations, doc, *, radius_search=radius_candidates, radius_fill=.7):
    used_heads, used_labels, used_polygons = owned_observations(doc, annotations)
    heads = [head for head in arrow_observations(annotations['heads'], ink)
             if head['id'] not in used_heads]
    labels = [label for label in text_observations(annotations['lines'])
              if label['id'] not in used_labels and not overlaps_owned_label(label['polygon'], used_polygons)]
    if len(labels) > 500:
        return []
    height = ink.shape[0]
    curves = [(e.dxf.handle, np.array([e.dxf.center.x, height-1-e.dxf.center.y]), e.dxf.radius,
               (e.dxf.start_angle, e.dxf.end_angle) if e.dxftype() == 'ARC' else None)
              for e in doc.modelspace().query('ARC CIRCLE') if e.dxf.radius >= 8]
    initial = []
    pairs = list(combinations(heads, 2))
    for a, b in pairs:
        result = linear_candidate(ink, a, b, labels) or angular_candidate(ink, a, b, labels, curves)
        if result:
            initial.append(dict(result, heads=[a, b]))
    scales = [p['px_per_label'] for p in initial if 'px_per_label' in p]
    scale = None
    if scales:
        consensus = max(scales, key=lambda anchor: sum(abs(value-anchor) <= .12*anchor for value in scales))
        agreed = [value for value in scales if abs(value-consensus) <= .12*consensus]
        if len(agreed) >= 2:
            scale = float(np.median(agreed))
            initial = [p for p in initial if abs(p.get('px_per_label', scale)-scale) <= .12*scale]
        elif len(scales) == 1:
            scale = scales[0]
    accepted = list(nonoverlapping(initial, used_heads, used_labels, used_polygons))
    radial = []
    for a, b in pairs:
        if {a['id'], b['id']} & used_heads:
            continue
        result = radial_candidate(ink, a, b, labels, curves, scale)
        if result:
            radial.append(dict(result, heads=[a, b]))
    accepted.extend(nonoverlapping(radial, used_heads, used_labels, used_polygons))
    radius_heads = heads if radius_fill == .7 else list(arrow_observations(
        annotations['heads'], ink, minimum_fill=radius_fill))
    radius_heads = [head for head in radius_heads if head['id'] not in used_heads]
    accepted.extend(nonoverlapping(radius_search(ink, radius_heads, labels, curves, scale),
                                   used_heads, used_labels, used_polygons))
    return accepted


def write_dimension(doc, proposal, height, binding):
    def point(p):
        return [float(p[0]), height-1-float(p[1])]

    label, kind = proposal['label'], proposal['kind']
    text = proposal['text']
    if kind == 'diameter':
        text = '%%c'+text
    elif kind == 'radius':
        text = 'R'+text
    a, b, *extra = proposal['anchors']
    if extra and (b-a) @ -perpendicular(extra[0]-a) > 0:
        b, extra[0] = extra[0], b
    props = dict(kind=kind, a=point(a), b=point(b), position=point(proposal['position']),
                 text=text, text_height=max(3, min(30, label['height']*.68)),
                 arrow_size=float(np.median([head['length'] for head in proposal['heads']])))
    if kind == 'linear':
        props['angle'] = proposal['angle']
    if extra:
        props['c'] = point(extra[0])
    if 'shelf_length' in proposal:
        props.update(shelf_length=proposal['shelf_length'], text_height=min(props['text_height'], label['height']*.55))
    entity = dimension(doc.modelspace(), props, {'layer': 'DIMENSIONS_DRAFT', 'lineweight': 13},
                       extension_overhang=proposal.get('extension_overhang'))
    if proposal.get('anchor_handle'):
        if DIM_SOURCE_APPID not in doc.appids:
            doc.appids.new(DIM_SOURCE_APPID)
        entity.set_xdata(DIM_SOURCE_APPID, [(1005, proposal['anchor_handle'])])
    record = dict(id='recovered/'+label['id'], kind=kind, type='DIMENSION', handle=entity.dxf.handle,
                  evidence_mode='automatic_arrow_ocr_draft', head_ids=[h['id'] for h in proposal['heads']],
                  ocr_line_ids=[label['id']], observed_text=label['text'], displayed_text=text,
                  label_polygon_px=np.asarray(label['polygon'], dtype=float).tolist(),
                  points_px=[p.tolist() for p in proposal['anchors']], placement_px=proposal['position'].tolist(),
                  native_measurement=float(entity.get_measurement()), visible=True, binding=binding,
                  physical_scale_confirmed=False, anchor_handle=proposal.get('anchor_handle'))
    if 'local_ocr' in label:
        record.update(evidence_mode='automatic_arrow_local_ocr_draft', ocr_line_ids=[],
                      local_ocr=label['local_ocr'])
    if 'extension_overhang' in proposal:
        record['extension_overhang_px'] = proposal['extension_overhang']
    if 'shelf_length' in proposal:
        record['shelf_length_px'] = proposal['shelf_length']
    attach(entity, record)
    return record


def arc_weight(gray, arc):
    span = (arc.end_angle-arc.start_angle) % 360
    angles = np.radians(arc.start_angle + np.linspace(.15, .85, 32)*span)
    radii = arc.radius + np.arange(-2, 2.1, .5)[:, None]
    x = arc.center.x + radii*np.cos(angles)
    y = gray.shape[0]-1-arc.center.y - radii*np.sin(angles)
    profile = cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return float(np.median((255-profile).sum(axis=0)))


def repair_arc_gaps(doc, ink, gray):
    """Keep the original fitted circle and join source-supported short gaps."""
    model = doc.modelspace()
    arcs = [e for e in model.query('ARC') if e.dxf.radius >= 12 and e.has_xdata(OBJECT_APPID)]
    if len(arcs) > 400:
        return []
    height = ink.shape[0]
    repairs = []
    weights = {arc: arc_weight(gray, arc.dxf) for arc in arcs}
    for _ in range(12):
        pairs = {}
        incoming = Counter()
        for a in arcs:
            ad = a.dxf
            for b in arcs:
                bd = b.dxf
                if (a is b or ad.layer != bd.layer or abs(ad.radius-bd.radius) > .3
                        or ad.center.distance(bd.center) > .3
                        or min(weights[a], weights[b])*1.4 < max(weights[a], weights[b])):
                    continue
                gap = (bd.start_angle-ad.end_angle) % 360
                total = (bd.end_angle-ad.start_angle) % 360
                old_spans = (ad.end_angle-ad.start_angle) % 360 + (bd.end_angle-bd.start_angle) % 360
                if not 0 < math.radians(gap)*ad.radius <= 5 or not math.isclose(total, old_spans+gap, abs_tol=.01):
                    continue
                angles = np.radians(np.linspace(ad.end_angle, ad.end_angle+gap, 9))
                points = np.column_stack((ad.center.x+ad.radius*np.cos(angles),
                                          height-1-ad.center.y-ad.radius*np.sin(angles)))
                if local_coverage(ink, points).all():
                    pairs.setdefault(a, []).append((b, points))
                    incoming[b] += 1
        removed = set()
        used = set()
        for a, choices in pairs.items():
            if len(choices) != 1:
                continue
            b, points = choices[0]
            if incoming[b] != 1 or a in used or b in used:
                continue
            existing, joined = read_provenance(a), read_provenance(b)
            proof = dict(handle=a.dxf.handle, other_handle=b.dxf.handle, other_object_id=joined['object_id'],
                         connector_px=points.tolist())
            existing.update(source_members=existing['source_members']+joined['source_members'],
                            path_ids=list(dict.fromkeys(existing['path_ids']+joined['path_ids'])),
                            arc_gap_recovery=existing.get('arc_gap_recovery', []) +
                            joined.get('arc_gap_recovery', []) + [proof])
            a.dxf.end_angle = b.dxf.end_angle
            weights[a] = arc_weight(gray, a.dxf)
            _record(a, existing)
            model.delete_entity(b)
            removed.add(b)
            used.update((a, b))
            repairs.append(proof)
        if not removed:
            break
        arcs = [arc for arc in arcs if arc not in removed]
    return repairs


def annotation_mask(doc, proposals, raw):
    """Protect other curves where an annotation touches or crosses them."""
    shape = raw.shape
    mask = np.zeros(shape, np.uint8)
    protected = np.zeros(shape, np.uint8)
    ink = raw > 0
    for proposal in proposals:
        for points in proposal['paths']:
            cv2.polylines(mask, [np.rint(points).astype(np.int32)], False, 1, 3)
            tangent = np.gradient(points, axis=0)
            normal = tangent[:, ::-1] * [-1, 1]
            scale = np.linalg.norm(normal, axis=1).clip(1e-8)
            normal /= scale[:, None]
            # A transverse raster-only stroke can share these pixels
            # with a recovered shaft before it becomes a native object.
            through = (local_coverage(ink, points + 4*normal) & local_coverage(ink, points - 4*normal)
                       & (scale > .1))
            for head in proposal['heads']:
                through &= np.linalg.norm(points-head['tip'], axis=1) > head['length']+1
            for x, y in np.rint(points[through]).astype(int):
                cv2.circle(protected, (x, y), 2, 1, -1)
        for head in proposal['heads']:
            cv2.fillConvexPoly(mask, np.rint(head['polygon']).astype(np.int32), 1)
            cv2.circle(mask, tuple(np.rint(head['tip']).astype(int)), 2, 0, -1)
    drawable = doc.modelspace().query('LINE LWPOLYLINE ARC CIRCLE')
    moved = []
    for entity in drawable:
        if doc.layers.get(entity.dxf.layer).is_off():
            continue
        draw = paths(entity, fields(entity))
        if len(draw) != 1 or len(draw[0].get('points', ())) < 2:
            continue
        points = np.asarray(draw[0]['points'])
        points[:, 1] = shape[0]-1-points[:, 1]
        if entity.dxftype() in ('LINE', 'LWPOLYLINE') and entity.dxf.layer in (
                'DIMENSION_LINES_CV', 'EXTENSION_LINES_CV', 'THIN_GEOMETRY_DRAFT'):
            samples = np.concatenate([segment(a, b) for a, b in zip(points[:-1], points[1:])])
            x, y = np.rint(samples).astype(int).T
            if (len(samples) >= 6 and (0 <= x).all() and (x < shape[1]).all() and (0 <= y).all()
                    and (y < shape[0]).all() and mask[y, x].mean() >= .995):
                entity.dxf.layer = ANNOTATION_SOURCE
                moved.append(entity.dxf.handle)
                continue
        cv2.polylines(protected, [np.rint(points).astype(np.int32)], bool(draw[0].get('closed')), 1, 5)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    component_sizes = stats[:, cv2.CC_STAT_AREA]
    text_ids = set()
    for proposal in proposals:
        area = polygon_mask(shape, proposal['label']['polygon'])
        ids, counts = np.unique(labels[area & (raw > 0)], return_counts=True)
        text_ids.update(ids[counts == component_sizes[ids]].tolist())
    return ((mask > 0) | np.isin(labels, list(text_ids))) & (protected == 0), moved


def move_residual(doc, mask):
    """Move only matched drawn pixels into the existing hidden source layer."""
    shape = mask.shape
    layers = {}
    model = doc.modelspace()
    for entity in list(model.query('SOLID')):
        layer = entity.dxf.layer
        if doc.layers.get(layer).is_off():
            continue
        vertices = np.asarray([getattr(entity.dxf, 'vtx'+str(i)) for i in range(4)])[:, :2]
        low, high = vertices.min(0), vertices.max(0)
        left, right = int(round(low[0]+.5)), int(round(high[0]+.5))
        top, bottom = int(round(shape[0]-.5-high[1])), int(round(shape[0]-.5-low[1]))
        if not (0 <= left < right <= shape[1] and 0 <= top < bottom <= shape[0]
                and mask[top:bottom, left:right].any()):
            continue
        if layer not in layers:
            layers[layer] = np.zeros(shape, bool)
        layers[layer][top:bottom, left:right] = True
        model.delete_entity(entity)
    moved = np.zeros(shape, bool)
    for layer, ink in layers.items():
        moved |= ink & mask
        _solids(model, ink & ~mask, shape[0], layer)
    _solids(model, moved, shape[0], ANNOTATION_SOURCE)
    return moved


def export_recovered(target, packet, annotations, report, *, render=True, recover=None, source_mask=annotation_mask):
    target = Path(target)
    gray = packet['gray']
    doc = ezdxf.readfile(target)
    _, raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = (raw > 0) | (gray < 205)
    repairs = repair_arc_gaps(doc, raw > 0, gray)
    observations = {**annotations, 'consumed_ocr_line_ids': report['consumed_ocr_line_ids']}
    proposals = candidates(ink, observations, doc) if recover is None else recover(gray, ink, observations, doc)
    if not proposals and not repairs:
        report['arrow_dimension_recovery'] = dict(recovered=0, arc_gap_repairs=[], annotation_pixels=0)
        if render:
            render_review_dxf(target, target.with_suffix('.png'))
        target.with_suffix('.json').write_bytes(encoded(report))
        return report
    source_ids = {row['label']['id'] for row in proposals if 'local_ocr' not in row['label']}
    hidden_texts = set()
    for entity in doc.modelspace().query('TEXT MTEXT'):
        if entity.dxf.layer != 'TEXT_DRAFT':
            continue
        record = provenance(entity)
        if record and record.get('ocr_line_id') in source_ids:
            entity.dxf.layer = 'TEXT_REVIEW'
            hidden_texts.add(entity.dxf.handle)
    removed = 0
    moved_curves = []
    if proposals:
        mask, moved_curves = source_mask(doc, proposals, raw)
        moved = move_residual(doc, mask)
        removed = int(moved.sum())
        if removed:
            for suffix, combine in (('residual', lambda pixels: pixels & ~moved),
                                    ('replaced', lambda pixels: pixels | moved)):
                path = target.with_name(target.stem+'-'+suffix+'.png')
                pixels = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                if pixels is None or pixels.shape != gray.shape:
                    raise ValueError('Missing source partition for recovered dimensions')
                if suffix == 'residual' and np.any(moved & (pixels == 0)):
                    raise ValueError('Recovered dimension movement differs from source partition')
                ok, data = cv2.imencode('.png', combine(pixels > 0).astype(np.uint8)*255)
                if not ok:
                    raise ValueError('Failed to write recovered dimension source partition')
                path.write_bytes(data.tobytes())
    emitted = [write_dimension(doc, row, gray.shape[0], annotations['binding']) for row in proposals]
    doc.saveas(target)
    readback = ezdxf.readfile(target)
    audit = readback.audit()
    if audit.errors or audit.fixes or any(provenance(readback.entitydb[r['handle']]) != r for r in emitted):
        raise ValueError('Recovered dimension DXF failed readback')
    if render:
        render_review_dxf(target, target.with_suffix('.png'))
    report['annotations'].extend(emitted)
    for record in report['annotations']:
        if record['handle'] in hidden_texts:
            record.update(visible=False, reason='replaced_in_native_dimension')
    report['visible_text_count'] -= len(hidden_texts)
    report['consumed_ocr_line_ids'] = sorted(set(report['consumed_ocr_line_ids']) | source_ids)
    report['native_dimension_count'] += len(emitted)
    report['geometry']['object_count'] -= len(repairs)
    if repairs:
        report['geometry']['kind_counts']['arc'] -= len(repairs)
    report['residual_pixels'] -= removed
    report['annotation_replaced_pixels'] += removed
    report['counts'] = dict(Counter(e.dxftype() for e in readback.modelspace()))
    report['dxf_sha256'] = digest(target)
    report['arrow_dimension_recovery'] = dict(recovered=len(emitted), annotation_pixels=removed,
                                                archived_curves=moved_curves, arc_gap_repairs=repairs,
                                                kinds=dict(Counter(r['kind'] for r in emitted)))
    target.with_suffix('.json').write_bytes(encoded(report))
    return report
