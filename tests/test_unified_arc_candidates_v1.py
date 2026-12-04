from copy import deepcopy
import io

import cv2
import ezdxf
import numpy as np
import pytest

from cad_recovery import unified_arc_candidates_v1 as arcs
from cad_recovery.cad_object_export_v2 import APPID, _provenance, read_provenance
from cad_recovery.native_annotation_export_v1 import APPID as ANNOTATION_APPID, attach


def scene(*, end=50., start=52., branch=False, overlap=False, foreign=False, gap_ink=True):
    gray = np.full((201, 201), 255, np.uint8)
    # Source pixels around the fitted circle, including the small missing
    # vector interval. No source pixels are assigned anew by the join.
    cv2.circle(gray, (100, 100), 60, 0, 1)
    if not gap_ink:
        angles = np.radians(np.linspace(end - 3, start + 3, 80))
        points = np.column_stack((100+60*np.cos(angles), 100-60*np.sin(angles)))
        for x, y in np.rint(points).astype(int):
            cv2.circle(gray, (x, y), 3, 255, -1)
    binding = dict(source_pixel_sha256=arcs.array_sha(gray), test_frame='working')
    doc = ezdxf.new('R2010')
    doc.units = 0
    doc.layers.new('PART_CV')
    doc.appids.new(APPID)

    def native(begin, finish, index, *, path=None, interval=None, sha=None):
        entity = doc.modelspace().add_arc((100, 100), 60, begin, finish, dxfattribs={'layer': 'PART_CV'})
        obj = dict(id='arc/'+str(index), source_members=[dict(candidate_id='candidate/'+str(index),
            path_id=path or 'path/'+str(index), source_observation_id=path or 'source/'+str(index),
            source_index_interval=interval or [0, 50])], path_ids=[path or 'path/'+str(index)],
            kind='arc', role=1, fit_max_px=.2, fit_p95_px=.1)
        _provenance(entity, obj, sha or binding['source_pixel_sha256'])
        return entity

    first = native(0, end, 1)
    second = native(start, 110, 2, path='source/1' if overlap else None,
                    interval=[30, 60] if overlap else None, sha='f'*64 if foreign else None)
    if branch:
        native(start + .5, 120, 3)
    return gray, binding, doc, first, second


def propose(gray, binding, doc):
    return arcs.propose(dict(gray=gray), dict(binding=binding), doc)


def test_positive_join_is_readonly_then_archives_sources_and_keeps_fitted_circle():
    gray, binding, doc, a, b = scene()
    circle = doc.modelspace().add_circle((30, 30), 8)
    circle_tags = arcs._tags(circle)
    before_doc, before_gray = arcs.document_digest(doc), gray.copy()
    before_a, before_b = arcs._tags(a), arcs._tags(b)
    result = propose(gray, binding, doc)
    assert len(result['operations']) == 1
    assert before_doc == arcs.document_digest(doc) == result['baseline_doc_sha256']
    assert np.array_equal(gray, before_gray)
    assert arcs._tags(a) == before_a and arcs._tags(b) == before_b
    operation = result['operations'][0]
    assert operation['replacement']['model']['center'] == list(a.dxf.center)
    assert operation['replacement']['model']['radius'] == a.dxf.radius
    assert operation['bridge']['new_owned_pixels'] == 0
    assert operation['operation_sha256'] == arcs.operation_digest(operation)

    applied = arcs.apply_checked(doc, gray, result)
    assert applied['new_owned_pixels'] == 0 and not applied['geometry_owned_mask_changed']
    assert len(applied['ledger']) == 1
    handle = applied['ledger'][0]['handle']
    joined = doc.entitydb[handle]
    assert handle not in (a.dxf.handle, b.dxf.handle)
    assert joined.dxftype() == 'ARC' and joined.dxf.start_angle == 0 and joined.dxf.end_angle == 110
    assert joined.dxf.center == a.dxf.center and joined.dxf.radius == a.dxf.radius
    assert applied['handle_map'] == {a.dxf.handle: handle, b.dxf.handle: handle}
    assert a.dxf.layer == b.dxf.layer == arcs.ARCHIVE_LAYER
    assert doc.layers.get(arcs.ARCHIVE_LAYER).is_off()
    assert arcs._tags(circle) == circle_tags
    for entity, tags in ((a, before_a), (b, before_b)):
        entity.dxf.layer = 'PART_CV'
        assert arcs._tags(entity) == tags
        entity.dxf.layer = arcs.ARCHIVE_LAYER
    proof = read_provenance(joined)
    assert proof['object_id'].startswith('unified-arc/')
    assert len(proof['source_members']) == 2
    assert proof['arc_join']['fitted_circle_retained_from_handle'] == a.dxf.handle
    with pytest.raises(ValueError, match='Stale'):
        arcs.apply_checked(doc, gray, result)
    stream = io.StringIO()
    doc.write(stream)
    reopened = ezdxf.read(io.StringIO(stream.getvalue()))
    assert read_provenance(reopened.entitydb[handle]) == proof
    audit = reopened.audit()
    assert not audit.errors and not audit.fixes


@pytest.mark.parametrize('option,reason', [
    ('overlap', 'overlapping_source_intervals'),
    ('foreign', 'Foreign native source frame'),
    ('branch', 'ambiguous_arc_join'),
])
def test_conflicting_source_or_branch_is_withheld(option, reason):
    gray, binding, doc, _, _ = scene(**{option: True})
    before = arcs.document_digest(doc)
    result = propose(gray, binding, doc)
    assert not result['operations']
    assert any(row['reason'] == reason for row in result['rejections'])
    assert arcs.document_digest(doc) == before


def test_unobserved_gap_is_not_invented_and_large_gap_is_not_joined():
    for options in (dict(gap_ink=False), dict(start=65)):
        gray, binding, doc, _, _ = scene(**options)
        result = propose(gray, binding, doc)
        assert not result['operations']


def test_distinct_nearby_fitted_circles_remain_distinct():
    gray, binding, doc, _, b = scene()
    b.dxf.radius += .2  # Previous repair accepted this; unified must not refit.
    assert not propose(gray, binding, doc)['operations']


def test_role_layer_hidden_or_preexisting_dimension_anchor_prevent_transfer():
    for change in ('layer', 'role', 'hidden', 'anchor', 'reactor'):
        gray, binding, doc, a, b = scene()
        if change == 'layer':
            doc.layers.new('THIN_GEOMETRY_DRAFT')
            b.dxf.layer = 'THIN_GEOMETRY_DRAFT'
        elif change == 'role':
            proof = read_provenance(b)
            proof['role'] = 2
            arcs._record(b, proof)
        elif change == 'hidden':
            a.dxf.invisible = 1
        else:
            doc.appids.new('CAD_EDITOR_DIM_SOURCE')
            dim = doc.modelspace().add_radius_dim(center=(100, 100), radius=60, angle=0).dimension
            if change == 'anchor':
                dim.set_xdata('CAD_EDITOR_DIM_SOURCE', [(1005, a.dxf.handle)])
            else:
                a.set_reactors([dim.dxf.handle])
        assert not propose(gray, binding, doc)['operations']


def test_foreign_page_tampered_operation_and_stale_document_fail_before_mutation():
    gray, binding, doc, _, _ = scene()
    before = arcs.document_digest(doc)
    with pytest.raises(ValueError, match='frame'):
        propose(gray, dict(source_pixel_sha256='0'*64), doc)
    result = propose(gray, binding, doc)
    tampered = deepcopy(result)
    tampered['operations'][0]['replacement']['model']['radius'] += 10
    with pytest.raises(ValueError, match='operations'):
        arcs.apply_checked(doc, gray, tampered)
    assert arcs.document_digest(doc) == before
    doc.modelspace().add_line((1, 1), (2, 2))
    changed = arcs.document_digest(doc)
    with pytest.raises(ValueError, match='Stale'):
        arcs.apply_checked(doc, gray, result)
    assert arcs.document_digest(doc) == changed


@pytest.mark.parametrize('kind', ['DIMENSION', 'LEADER'])
def test_json_only_native_annotation_anchor_preserves_original_arc(kind):
    gray, binding, doc, a, _ = scene()
    doc.appids.new(ANNOTATION_APPID)
    if kind == 'DIMENSION':
        annotation = doc.modelspace().add_radius_dim(center=(100, 100), radius=60, angle=0).dimension
    else:
        annotation = doc.modelspace().add_leader([(100, 100), (160, 100)])
    attach(annotation, dict(id='native-annotation/1', anchor_handle=a.dxf.handle.lower()))
    assert not any(tag.code == 1005 for tag in arcs.TagCollector.dxftags(annotation))
    before = arcs.document_digest(doc)
    result = propose(gray, binding, doc)
    assert not result['operations']
    assert any('anchors this ARC' in row['reason'] for row in result['rejections'])
    arcs.apply_checked(doc, gray, result)
    assert arcs.document_digest(doc) == before


def test_corrupt_native_annotation_provenance_fails_before_arc_proposal():
    gray, binding, doc, a, _ = scene()
    doc.appids.new(ANNOTATION_APPID)
    annotation = doc.modelspace().add_leader([(100, 100), (160, 100)])
    attach(annotation, dict(id='native-annotation/1', anchor_handle=a.dxf.handle))
    annotation.discard_xdata(ANNOTATION_APPID)
    before = arcs.document_digest(doc)
    with pytest.raises(ValueError, match='annotation anchor provenance'):
        propose(gray, binding, doc)
    assert arcs.document_digest(doc) == before


def test_nearly_closed_competing_wrap_is_withheld_and_no_circle_is_created():
    gray, binding, doc, _, _ = scene(end=178, start=180)
    # Reverse wrap creates a nearly complete circle candidate: the exact
    # full-circle case is not delegated to an ARC transfer.
    for entity in doc.modelspace().query('ARC'):
        if entity.dxf.start_angle == 180:
            entity.dxf.end_angle = 359
    result = propose(gray, binding, doc)
    assert not result['operations']
    assert any(row['reason'] == 'ambiguous_arc_join' for row in result['rejections'])
    assert not doc.modelspace().query('CIRCLE')
    arcs.apply_checked(doc, gray, result)
    assert not doc.modelspace().query('CIRCLE')
