from copy import deepcopy
import cv2
import numpy as np
import pytest

from cad_recovery.cad_axis_crossing_v1 import apply
from cad_recovery.cad_axis_pattern_v4 import _edges
from cad_recovery.grid_role_revision_v1 import sha


def packet(angle=0, irregular=False):
    gray = np.full((700, 700), 255, np.uint8)
    roles = np.full_like(gray, 255)
    geometry = []; objects = []
    theta = np.radians(angle)
    rotate = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    transform = lambda p: (np.asarray(p, float)-[230., 50.]) @ rotate.T+[350., 350.]
    def line(name, a, b, kind='line'):
        ends = transform([a, b])
        mask = np.zeros_like(gray)
        cv2.line(mask, tuple(np.rint(ends[0]).astype(int)), tuple(np.rint(ends[1]).astype(int)), 255, 1)
        yy, xx = np.nonzero(mask)
        points = np.c_[xx, yy]
        delta = ends[1]-ends[0]
        points = points[np.argsort((points-ends[0]) @ delta)]
        gray[mask > 0] = 0
        member = dict(candidate_id=name, path_id=name, source_index_interval=[0, len(points)-1])
        geometry.append(dict(id=name, support_points=points.tolist(), source_index_interval=[0, len(points)-1]))
        objects.append(dict(id=name, kind=kind, role=255, points_px=ends.tolist(), support_points=points.tolist(),
                            source_members=[member], path_ids=[name], closed=False))
    spans = [(10, 90), (104, 116), (130, 168), (172, 210), (224, 236), (250, 330), (344, 356), (370, 450)]
    if irregular:
        spans[4] = (229, 241)
    for i, (a, b) in enumerate(spans):
        line('dash-'+str(i), [a, 50], [b, 50])
    line('contact', [168, 50], [172, 50], 'polyline')
    line('foreign', [170, 20], [170, 80])
    return dict(objects=objects, source_sha256=sha(gray), search_complete=True), gray, roles, geometry


@pytest.mark.parametrize('angle', [0, 30, 90, 137])
def test_source_bound_crossing_does_not_consume_foreign_owner(angle):
    assembly, gray, roles, geometry = packet(angle)
    before = deepcopy(assembly)
    result = apply(assembly, gray, roles, geometry)
    assert assembly == before
    assert len(result['axis_crossing']['accepted']) == 1
    assert _edges(result['objects']) == _edges(assembly['objects'])
    for name in ('contact', 'foreign'):
        assert next(o for o in result['objects'] if o['id'] == name) == next(o for o in before['objects'] if o['id'] == name)
    axis = next(o for o in result['objects'] if o.get('axis_pattern_evidence'))
    proof = axis['axis_pattern_evidence']
    assert proof['native_dash_to_source_cell_max_px'] <= 2
    assert proof['native_dash_to_source_cell_p95_px'] <= 1.25
    assert proof['source_points_refitted'] is False
    assert not axis['semantic_ownership_confirmed']


def test_irregular_gap_is_not_excused_by_foreign_contact():
    assembly, gray, roles, geometry = packet(irregular=True)
    result = apply(assembly, gray, roles, geometry)
    assert result['axis_crossing']['accepted'] == []
    assert result['objects'] == assembly['objects']


def test_text_protection_and_source_binding_are_required():
    assembly, gray, roles, geometry = packet()
    protected = np.zeros_like(gray, bool); protected[350, 350] = True
    result = apply(assembly, gray, roles, geometry, text_protection=protected)
    assert result['axis_crossing']['accepted'] == []
    gray[0, 0] = 0
    with pytest.raises(ValueError, match='bound source'):
        apply(assembly, gray, roles, geometry)


def test_incomplete_search_publishes_no_partial_axes(monkeypatch):
    from cad_recovery import cad_axis_crossing_v1 as module
    assembly, gray, roles, geometry = packet()
    monkeypatch.setitem(module.POLICY, 'maximum_pair_checks', 1)
    result = apply(assembly, gray, roles, geometry)
    assert result['axis_crossing']['complete'] is False
    assert result['axis_crossing']['accepted'] == []
    assert result['objects'] == assembly['objects']


def test_existing_center_is_preserved_and_not_reused():
    assembly, gray, roles, geometry = packet()
    once = apply(assembly, gray, roles, geometry)
    twice = apply(once, gray, roles, geometry)
    assert twice['axis_crossing']['accepted'] == []
    assert twice['objects'] == once['objects']
