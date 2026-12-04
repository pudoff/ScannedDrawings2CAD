"""Use the scan to restore the shelf of a native diametric dimension."""

import math

import numpy as np

from .native_dimension_recovery_v1 import local_coverage, norm, segment, unit


def observed_shelf(ink, proposal):
    label = proposal['label']
    polygon = label['polygon']
    baseline = unit(polygon[1] - polygon[0])
    center, tip = proposal['anchors']
    direction = unit(tip - center)
    if abs(baseline[0]) < .94 or abs(direction[0]) < .12 or abs(direction[1]) <= .2:
        return None

    height, width = ink.shape
    x_span = np.ptp(polygon[:, 0])
    text_center = label['center']
    text_height = label['height']
    left = max(0, math.floor(polygon[:, 0].min() - .25 * x_span))
    right = min(width, math.ceil(polygon[:, 0].max() + .25 * x_span) + 1)
    top = max(0, math.ceil(text_center[1] + .15 * text_height))
    bottom = min(height, math.ceil(text_center[1] + .85 * text_height))
    head_length = max(head['length'] for head in proposal['heads'])
    candidates = []
    for y in range(top, bottom):
        distance = (y - tip[1]) / direction[1]
        if not head_length <= distance <= 5 * head_length:
            continue
        elbow = tip + direction * distance
        changes = np.flatnonzero(np.diff(np.r_[False, ink[y, left:right], False])) + left
        for start, stop in zip(changes[::2], changes[1::2]):
            if not max(12, .5 * x_span) <= stop - start <= 1.4 * x_span:
                continue
            if not start < text_center[0] < stop or start == left or stop == right:
                continue
            near, far = (start, stop - 1) if direction[0] > 0 else (stop - 1, start)
            error = abs(near - elbow[0])
            if error > 3 or local_coverage(ink, segment(tip, elbow)).mean() < .88:
                continue
            end = np.array([far, y], dtype=float)
            candidates.append((stop - start - 2 * error, elbow, end))
    if not candidates:
        return None
    _, elbow, end = max(candidates, key=lambda item: item[0])
    return elbow, end


def recover_shelves(ink, proposals):
    for proposal in proposals:
        if proposal['kind'] != 'diameter':
            continue
        shelf = observed_shelf(ink, proposal)
        if shelf is None:
            continue
        elbow, end = shelf
        tip = proposal['anchors'][1]
        proposal.update(position=elbow, shelf_length=float(norm(end - elbow)),
                        extension_intervals=[(tip, elbow), (elbow, end)])
        proposal['paths'].extend((segment(tip, elbow), segment(elbow, end)))
    return proposals
