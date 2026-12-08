from copy import deepcopy
import io
import math

import cv2
import ezdxf
import numpy as np
import pytest

from cad_recovery import arc_crossing_recovery_v1 as recovery
from cad_recovery import unified_arc_candidates_v1 as base
from test_unified_arc_candidates_v1 import scene


def crossing_scene(*, through=True, observed=True):
    gray, binding, doc, a, b = scene()
    direction = np.array([math.cos(math.radians(51)), math.sin(math.radians(51))])
    center = np.array([100., 100.])
    start, end = center+40*direction, center+(80 if through else 60)*direction
    line = doc.modelspace().add_line(start, end)
    if observed:
        points = np.array([start, end]); points[:, 1] = 200-points[:, 1]
        cv2.line(gray, tuple(np.rint(points[0]).astype(int)),
                 tuple(np.rint(points[1]).astype(int)), 0, 1)
    binding['source_pixel_sha256'] = base.array_sha(gray)
    for arc in (a, b):
        proof = base.read_provenance(arc)
        proof['source_sha256'] = binding['source_pixel_sha256']
        # Both arcs deliberately have UNKNOWN roles: this alone is insufficient.
        proof['role'] = 255
        base._record(arc, proof)
    return gray, binding, doc, a, b, line


def test_two_sided_observed_crossing_repairs_gap_preserving_every_other_entity():
    gray, binding, doc, a, b, line = crossing_scene()
    before = {e.dxf.handle: base._tags(e) for e in doc.modelspace()}
    result = recovery.propose(dict(gray=gray), dict(binding=binding), doc)
    assert len(result['operations']) == 1
    assert result['operations'][0]['crossing_evidence']['two_sided_source_support']
    assert base.document_digest(doc) == result['baseline_doc_sha256']
    receipt = recovery.apply_checked(doc, gray, result)
    assert len(receipt['ledger']) == 1
    joined = doc.entitydb[receipt['ledger'][0]['handle']]
    assert (joined.dxf.start_angle, joined.dxf.end_angle) == (0, 110)
    assert tuple(joined.dxf.center) == tuple(a.dxf.center)
    assert joined.dxf.radius == a.dxf.radius
    assert not receipt['geometry_owned_mask_changed'] and receipt['new_owned_pixels'] == 0
    assert base._tags(line) == before[line.dxf.handle]
    assert doc.layers.get(recovery.ARCHIVE_LAYER).is_off()
    for old in (a, b):
        old.dxf.layer = 'PART_CV'
        assert base._tags(old) == before[old.dxf.handle]
        old.dxf.layer = recovery.ARCHIVE_LAYER
    stream = io.StringIO(); doc.write(stream)
    reopened = ezdxf.read(io.StringIO(stream.getvalue()))
    assert base.read_provenance(reopened.entitydb[joined.dxf.handle])['arc_crossing_recovery']
    audit = reopened.audit()
    assert not audit.errors and not audit.fixes


@pytest.mark.parametrize('through,observed', [(False, True), (True, False)])
def test_t_junction_and_unobserved_vector_crossing_never_join_unknown_arcs(through, observed):
    gray, binding, doc, *_ = crossing_scene(through=through, observed=observed)
    before = base.document_digest(doc)
    result = recovery.propose(dict(gray=gray), dict(binding=binding), doc)
    assert not result['operations']
    assert any(r['reason'] == 'two_sided_transverse_source_crossing_missing' for r in result['rejections'])
    recovery.apply_checked(doc, gray, result)
    assert base.document_digest(doc) == before


def test_same_circle_without_crossing_is_not_semantic_evidence():
    gray, binding, doc, *_ = scene()
    assert base.propose(dict(gray=gray), dict(binding=binding), doc)['operations']
    assert not recovery.propose(dict(gray=gray), dict(binding=binding), doc)['operations']


def test_other_boundary_at_gap_and_different_display_styles_are_preserved():
    for option in ('boundary', 'style'):
        gray, binding, doc, _, b, _ = crossing_scene()
        if option == 'style':
            b.dxf.color = 3
        else:
            phi = math.radians(51)
            point = np.array([100., 100.])+60*np.array([math.cos(phi), math.sin(phi)])
            tangent = np.array([-math.sin(phi), math.cos(phi)])
            doc.modelspace().add_line(point, point+30*tangent)
        result = recovery.propose(dict(gray=gray), dict(binding=binding), doc)
        assert not result['operations']
        assert any(r['reason'] == ('arc_display_styles_differ' if option == 'style'
                                   else 'foreign_endpoint_at_arc_gap') for r in result['rejections'])


def test_tampered_crossing_evidence_or_stale_source_fails_before_mutation():
    gray, binding, doc, *_ = crossing_scene()
    before = base.document_digest(doc)
    result = recovery.propose(dict(gray=gray), dict(binding=binding), doc)
    tampered = deepcopy(result)
    tampered['operations'][0]['crossing_evidence']['crossing_lines'][0]['support'][0] = False
    with pytest.raises(ValueError, match='evidence differs'):
        recovery.apply_checked(doc, gray, tampered)
    altered = gray.copy(); altered[0, 0] = 0
    with pytest.raises(ValueError, match='Stale'):
        recovery.apply_checked(doc, altered, result)
    assert base.document_digest(doc) == before
