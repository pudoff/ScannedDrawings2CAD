"""Recover dimensions using oriented source crops and protect shared ink."""

from functools import partial
from itertools import combinations
import math

import cv2
import numpy as np

from . import native_dimension_recovery_v1 as previous
from .cad_editor_geometry_v1 import fields, paths
from .native_dimension_recovery_v1 import (
    LINEAR_LABEL, RADIAL_LABEL, arrow_observations, curve_contains,
    local_coverage, norm, perpendicular, segment, unit,
)


def radii(ink, heads, labels, curves, scale):
    radius_labels = [(label, match) for label in labels
                     if (match := RADIAL_LABEL.fullmatch(label['text'])) and match[1] in ('R', 'Р')]
    for head in heads:
        tip, direction, length = head['tip'], head['direction'], head['length']
        matches = []
        for handle, center, radius, sector in curves:
            radial = unit(tip - center)
            contact = center + radial * radius
            offset = norm(contact - tip)
            if (offset > max(2.5, min(6, .22 * length)) or abs(radial @ direction) < .97
                    or not curve_contains((handle, center, radius, sector), contact)):
                continue
            along = radial if radial @ direction >= 0 else -radial
            for label, parsed in radius_labels:
                text_delta = contact - label['center']
                tail = text_delta @ along
                if not 1.2 * length < tail < max(100, radius * .8) or norm(text_delta) > 1.6 * tail:
                    continue
                value = float(parsed[2].replace(',', '.'))
                if scale is not None and abs(value * scale - radius) > .15 * radius:
                    continue
                shaft = segment(contact, contact - along * max(length * 1.6, tail * .66))
                # Check both the tail and the contact. Damage at the tip alone
                # does not invalidate a shaft confirmed away from the head.
                coverage = local_coverage(ink, shaft, radius=2)
                if coverage.mean() < .80 or coverage[math.ceil(length):].mean() < .85:
                    continue
                error = offset / length + (1 - abs(radial @ direction)) * 4 + (1 - coverage.mean())
                if scale is not None:
                    error += abs(value * scale - radius) / radius
                matches.append(dict(kind='radius', anchors=[center, contact], position=contact - along * tail,
                                    label=label, text=parsed[2] + parsed[3], paths=[shaft], error=float(error),
                                    anchor_handle=handle, heads=[head]))
        for label, _ in radius_labels:
            ranked = sorted((p for p in matches if p['label'] is label), key=lambda p: p['error'])
            if not ranked:
                continue
            best = ranked[0]
            if any(other['error'] - best['error'] < .10 and norm(other['anchors'][0] - best['anchors'][0]) > 1
                   for other in ranked[1:]):
                continue
            yield best


def isolated_label(gray, middle, axis, length, head_length):
    """Rectify one side of the shaft and exclude strokes crossing the crop boundary."""
    depth = round(np.clip(1.6 * head_length, 32, 70))
    width = round(.72 * length)
    normal = perpendicular(axis)
    origin = middle - axis * width / 2 - normal * depth
    transform = np.column_stack((axis, normal, origin))
    crop = cv2.warpAffine(gray, transform, (width, depth - 1), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    _, identities, stats, _ = cv2.connectedComponentsWithStats((crop < 218).astype(np.uint8))
    strokes = [i for i, (x, y, w, h, area) in enumerate(stats) if i and 0 < x and 0 < y
               and x + w < width and y + h < depth - 1 and area >= 9 and h >= .35 * head_length]
    if not 2 <= len(strokes) <= 6:
        return None
    kept = np.isin(identities, strokes)
    yy, xx = np.where(kept)
    left, top, right, bottom = xx.min(), yy.min(), xx.max() + 1, yy.max() + 1
    crop[~kept] = 255
    crop = cv2.copyMakeBorder(crop[top:bottom, left:right], 3, 3, 5, 5, cv2.BORDER_CONSTANT, value=255)
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    return crop, corners @ transform[:, :2].T + origin


def paired_feet(ink, a, b, normal, maximum):
    """Follow both extension lines through intervening crossings to their ends."""
    steps = np.arange(2, maximum + 1)
    choices = []
    for sign in (-1, 1):
        feet, lengths = [], []
        for head in (a, b):
            points = head['tip'] + steps[:, None] * normal * sign
            pixels = local_coverage(ink, points, radius=2)
            gaps = np.flatnonzero(np.convolve(~pixels, np.ones(6, int), mode='valid') == 6)
            if not len(gaps) or gaps[0] < max(11, .45 * head['length']):
                break
            end = gaps[0]
            if pixels[:end].mean() < .9:
                break
            feet.append(points[max(0, end - 3)])
            lengths.append(steps[end - 1])
        if len(feet) == 2:
            choices.append((min(lengths), feet))
    return max(choices, key=lambda row: row[0])[1] if choices else None


def contour_segments(doc, height):
    for curve in doc.modelspace().query('LINE LWPOLYLINE ARC CIRCLE'):
        if curve.dxf.layer not in ('PART_CV', 'GEOMETRY_DRAFT', 'THIN_GEOMETRY_DRAFT'):
            continue
        for path in paths(curve, fields(curve)):
            points = np.asarray(path.get('points', []), dtype=float).reshape(-1, 2)
            if len(points) < 2:
                continue
            points[:, 1] = height - 1 - points[:, 1]
            if path.get('closed'):
                points = np.vstack((points, points[0]))
            yield from zip(points[:-1], points[1:])


def snap_foot(foot, head, direction, contours, ink):
    if not len(contours):
        return foot
    # A supported intersection can lie slightly beyond a fitted segment end,
    # for example when the scan has a gap where the two strokes meet.
    tip = head['tip']
    start, end = contours[:, 0], contours[:, 1]
    relative = (start - tip) @ direction
    along = (end - start) @ direction
    sizes = np.linalg.norm(end - start, axis=1)
    crosses = (sizes >= .25) & (np.abs(along) >= .5 * sizes)
    if not crosses.any():
        return foot
    fractions = (-relative[crosses] / along[crosses]).clip(0, 1)
    points = start[crosses] + (end[crosses] - start[crosses]) * fractions[:, None]
    distances = np.linalg.norm(points - foot, axis=1)
    offsets = np.abs((points - tip) @ direction)
    supported = ((distances <= min(18, .7 * head['length'])) & (offsets <= 7)
                 & local_coverage(ink, points, radius=1))
    if not supported.any():
        return foot
    scores = distances + .35 * offsets
    scores[~supported] = np.inf
    return points[scores.argmin()]


def local_dimensions(gray, ink, heads, scale, recognize, contours, *, used_polygons=()):
    attempts = 0
    for a, b in combinations(heads, 2):
        p, q = a['tip'], b['tip']
        length, direction = norm(q - p), unit(q - p)
        head_length = max(a['length'], b['length'])
        if not 2 * head_length <= length <= 700 or min(-a['direction'] @ direction, b['direction'] @ direction) < .965:
            continue
        shaft = segment(p, q)
        if local_coverage(ink, shaft).mean() < .90:
            continue
        feet = paired_feet(ink, a, b, perpendicular(direction), min(420, math.ceil(2.5 * length)))
        if feet is None:
            continue
        middle = (p + q) / 2
        readings = []
        for axis in (direction, -direction):
            crop = isolated_label(gray, middle, axis, length, head_length)
            if crop is None:
                continue
            pixels, polygon = crop
            if previous.overlaps_owned_label(polygon, used_polygons):
                continue
            if attempts >= 24:
                return
            attempts += 1
            raw, confidence = recognize(pixels)
            parsed = LINEAR_LABEL.fullmatch(raw.strip())
            if not parsed or confidence < .92:
                continue
            value = float(parsed[1].replace(',', '.'))
            error = abs(value * scale - length) / length
            if error <= .06:
                readings.append((raw.strip(), error, confidence, polygon))
        if not readings or len({row[0] for row in readings}) > 1:
            continue
        raw, error, confidence, polygon = max(readings, key=lambda row: row[2])
        observed_feet = feet
        feet = [snap_foot(foot, head, direction, contours, ink) for foot, head in zip(feet, (a, b))]
        label = dict(id=f"local/{a['id']}/{b['id']}", text=raw, center=polygon.mean(0), polygon=polygon,
                     height=norm(polygon[3] - polygon[0]), local_ocr=dict(
                         confidence=confidence, raw=raw, polygon_px=polygon.tolist(),
                         px_per_unit=float(scale), scale_relative_error=float(error)))
        yield dict(kind='linear', anchors=feet, position=middle, label=label, text=raw,
                   paths=[shaft, segment(p, observed_feet[0]), segment(q, observed_feet[1])],
                   error=error + (1 - confidence),
                   angle=-math.degrees(math.atan2(direction[1], direction[0])), heads=[a, b])


def recover(gray, ink, annotations, doc, *, recognize):
    proposals = previous.candidates(ink, annotations, doc, radius_search=radii, radius_fill=.58)
    if recognize is None:
        return extend_dimensions(ink, proposals)
    scales = [p['px_per_label'] for p in proposals if p.get('px_per_label')]
    for row in proposals:
        if row['kind'] == 'diameter':
            value = float(row['text'].rstrip('*').replace(',', '.'))
            if value > 0:
                scales.append(2 * norm(row['anchors'][1] - row['anchors'][0]) / value)
    if not scales or max(scales) > 1.08 * min(scales):
        return extend_dimensions(ink, proposals)
    used, used_labels, used_polygons = previous.owned_observations(doc, annotations)
    used.update(h['id'] for p in proposals for h in p['heads'])
    used_labels.update(p['label']['id'] for p in proposals)
    used_polygons.extend(np.asarray(p['label']['polygon'], dtype=np.float32) for p in proposals)
    heads = [h for h in arrow_observations(annotations['heads'], ink) if h['id'] not in used]
    if len(heads) < 2:
        return extend_dimensions(ink, proposals)
    contours = np.asarray(list(contour_segments(doc, gray.shape[0])), dtype=float)
    extra = local_dimensions(gray, ink, heads, np.median(scales), recognize, contours,
                             used_polygons=used_polygons)
    return extend_dimensions(ink, proposals + list(previous.nonoverlapping(
        extra, used, used_labels, used_polygons)))


def extend_dimensions(ink, proposals):
    """Follow visible extensions past the arrow and retain their observed overhang."""
    for proposal in proposals:
        if proposal['kind'] != 'linear':
            continue
        intervals, overhangs = [], []
        for head, path in zip(proposal['heads'], proposal['paths'][1:], strict=True):
            tip, foot = head['tip'], path[-1]
            direction = unit(tip - foot)
            steps = np.arange(1, max(5, math.ceil(.8 * head['length'])) + 4)
            points = tip + steps[:, None] * direction
            pixels = local_coverage(ink, points, radius=1)
            gaps = np.flatnonzero(np.convolve(~pixels, np.ones(4, int), mode='valid') == 4)
            # A stroke continuing past the search window can be the part edge.
            length = max(0, int(gaps[0]) - 1) if len(gaps) else 0
            if length >= 3 and pixels[:length].mean() >= .85:
                overhangs.append(length)
            end = tip + direction * length
            intervals.append((foot, end))
            if length:
                proposal['paths'].append(segment(tip, end))
        proposal['extension_intervals'] = intervals
        if overhangs:
            proposal['extension_overhang'] = float(np.median(overhangs))
    return proposals


def archive_extension_curves(doc, shape, proposals):
    """Move a whole vector only when it lies along an observed extension interval."""
    intervals = [(a, b) for proposal in proposals for a, b in proposal.get('extension_intervals', ())]
    archived = []
    if not intervals:
        return archived
    layers = ('DIMENSION_LINES_CV', 'EXTENSION_LINES_CV', 'THIN_GEOMETRY_DRAFT')
    for entity in doc.modelspace().query('LINE LWPOLYLINE'):
        if entity.dxf.layer not in layers or doc.layers.get(entity.dxf.layer).is_off():
            continue
        draw = paths(entity, fields(entity))
        if len(draw) != 1 or draw[0].get('closed') or not draw[0].get('points'):
            continue
        points = np.asarray(draw[0]['points'], dtype=float)
        points[:, 1] = shape[0] - 1 - points[:, 1]
        span = norm(points[-1] - points[0])
        if span < 5:
            continue
        for a, b in intervals:
            axis = unit(b - a)
            relative = points - a
            projection = relative @ axis
            if (abs(unit(points[-1] - points[0]) @ axis) >= .985
                    and np.max(np.abs(relative @ perpendicular(axis))) <= 1.75
                    and projection.min() >= -2 and projection.max() <= norm(b - a) + 2):
                if previous.ANNOTATION_SOURCE not in doc.layers:
                    doc.layers.new(previous.ANNOTATION_SOURCE).off()
                entity.dxf.layer = previous.ANNOTATION_SOURCE
                archived.append(entity.dxf.handle)
                break
    return archived


def source_mask(doc, proposals, raw):
    """Keep a transverse stroke with continuous flanks beyond a filled head."""
    archived = archive_extension_curves(doc, raw.shape, proposals)
    mask, moved = previous.annotation_mask(doc, proposals, raw)
    ink = raw > 0
    for proposal in proposals:
        for head in proposal['heads']:
            tip, direction = head['tip'], head['direction']
            width = norm(head['polygon'][1] - head['polygon'][2])
            flank = max(4, width * .7 + 2)
            centerline = segment(tip, tip - direction * head['length'])
            normal = perpendicular(direction)
            for angle in (-45, -30, -15, 0, 15, 30, 45):
                theta = math.radians(angle)
                cross = math.cos(theta) * normal + math.sin(theta) * direction
                for point in centerline:
                    offsets = np.arange(flank, flank + 5)
                    samples = offsets[:, None] * cross
                    if (local_coverage(ink, point + samples).all()
                            and local_coverage(ink, point - samples).all()):
                        patch = np.zeros((2 * math.ceil(flank) + 5,) * 2, np.uint8)
                        x, y = np.rint(point).astype(int)
                        padding = patch.shape[0] // 2
                        if padding <= x < raw.shape[1] - padding and padding <= y < raw.shape[0] - padding:
                            start, stop = np.rint(padding + np.array([-flank, flank])[:, None] * cross).astype(int)
                            cv2.line(patch, tuple(start), tuple(stop), 1, 2)
                            mask[y-padding:y+padding+1, x-padding:x+padding+1] &= patch == 0
    return mask, archived + moved


def recovery_pass(model_dir, *, decorate=None):
    engine = None

    def recognize(gray):
        from .ocr_engine import LocalOCREngine, _offline_backend_scope
        from rapidocr.ch_ppocr_rec.typings import TextRecInput

        nonlocal engine
        if engine is None:
            engine = LocalOCREngine(model_dir)
        with _offline_backend_scope():
            output = engine._backend.text_rec(TextRecInput(img=cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                                                          return_word_box=False))
        return (output.txts[0], float(output.scores[0])) if output.txts else ('', 0.)

    def proposals(gray, ink, annotations, doc):
        result = recover(gray, ink, annotations, doc, recognize=recognize if model_dir else None)
        return result if decorate is None else decorate(ink, result)

    return partial(previous.export_recovered, recover=proposals, source_mask=source_mask)
