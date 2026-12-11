"""Certify a separate ruling touched only by OCR polygon rasterization.

Every touched pixel centre must be outside one original long polygon edge and
at most half of each pixel cell may lie in the original continuous polygon.
The partial component must independently pass the unchanged digital-ruling
proof in one fixed two-pixel outward witness. No touched component is consumed.
"""
from fractions import Fraction
import cv2
import numpy as np

from .digital_text_ruling_v1 import digital_margin
from .text_digital_edges_v1 import clip_polygon

VERSION = 'quantized-polygon-boundary-ruling/1.0'
WITNESS_TRANSLATION_PX = 2
AREA_ROUNDOFF = 1e-9


def boundary_margin(labels, identity, polygon, budget):
    budget.guard()
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer) or labels.size > 4_000_000:
        raise ValueError('Bounded source connected-component labels required')
    if type(identity) not in (int, np.int32, np.int64) or identity <= 0:
        raise ValueError('Positive component identity required')
    p = np.asarray(polygon, float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError('Finite original OCR quadrilateral required')
    area = float(np.sum(p[:, 0]*np.roll(p[:, 1], -1)-p[:, 1]*np.roll(p[:, 0], -1)))
    if area == 0:
        return None
    orientation = 1 if area > 0 else -1
    h, w = labels.shape
    lo = np.maximum(0, np.floor(p.min(0)).astype(int)-1)
    hi = np.minimum([w, h], np.ceil(p.max(0)).astype(int)+2)
    if np.any(hi <= lo):
        return None
    budget.charge(int(np.prod(hi-lo)))
    local = labels[lo[1]:hi[1], lo[0]:hi[0]] == identity
    region = np.zeros(local.shape, np.uint8)
    # Round in the original coordinate frame, exactly as polygon_mask does.
    cv2.fillConvexPoly(region, np.rint(p).astype(np.int32)-lo, 1)
    yy, xx = np.nonzero(local & (region > 0))
    if not len(xx):
        return None
    points = np.c_[xx+lo[0], yy+lo[1]]
    rational = [[Fraction(float(v)) for v in q] for q in p]
    signs = []
    for x, y in points:
        values = []
        for index in range(4):
            a, b = rational[index], rational[(index+1) % 4]
            values.append(orientation*((b[0]-a[0])*(int(y)-a[1])-(b[1]-a[1])*(int(x)-a[0])))
        if all(v > 0 for v in values):
            return None
        signs.append(values)
    edges = [edge for edge in (0, 2) if all(row[edge] <= 0 for row in signs)]
    if len(edges) != 1:
        return None
    fractions = []
    for x, y in points:
        cell = np.array([[x-.5, y-.5], [x+.5, y-.5], [x+.5, y+.5], [x-.5, y+.5]])
        for index in range(4):
            edge = p[(index+1) % 4]-p[index]
            outward = orientation*np.array([edge[1], -edge[0]])
            cell = clip_polygon(cell, outward, float(outward @ p[index]))
            if not len(cell):
                break
        if len(cell) < 3:
            return None
        # Translate before the shoelace sum to avoid cancellation at large x/y.
        cell -= [x, y]
        fraction = abs(float(np.sum(cell[:, 0]*np.roll(cell[:, 1], -1)-cell[:, 1]*np.roll(cell[:, 0], -1))))/2
        if not 0 < fraction <= .5+AREA_ROUNDOFF:
            return None
        fractions.append(fraction)
    edge = edges[0]
    direction = p[(edge+1) % 4]-p[edge]
    length = np.linalg.norm(direction)
    if length <= 0:
        return None
    outward = orientation*np.array([direction[1], -direction[0]])/length
    witness = p+WITNESS_TRANSLATION_PX*outward
    proof = digital_margin(labels, identity, witness, budget)
    if proof is None:
        return None
    return dict(version=VERSION, component_id=int(identity), original_polygon_px=p.tolist(),
                raster_contact_pixels=len(points), contact_pixel_centres=points.tolist(),
                strict_interior_pixel_centres=0, rational_halfplane_tests=True,
                maximum_contact_cell_area_fraction=max(fractions),
                total_contact_cell_area_px=sum(fractions),
                component_pixels_in_bounded_context=int(local.sum()),
                contacted_long_edge=edge, witness_translation_px=WITNESS_TRANSLATION_PX,
                witness_polygon_px=witness.tolist(), independent_digital_ruling=proof,
                original_polygon_changed=False, partial_component_pixels_consumed=False)
