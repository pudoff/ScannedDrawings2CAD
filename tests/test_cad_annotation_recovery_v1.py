import cv2
import ezdxf
import numpy as np

from cad_recovery.cad_editor_geometry_v1 import apply, dimension_fields, dimension_source, read_dxf
from cad_recovery.cad_object_export_v2 import APPID, _provenance, read_provenance
from cad_recovery.diameter_shelf_recovery_v1 import observed_shelf, recover_shelves
from cad_recovery.native_dimension_recovery_v1 import annotation_mask, candidates, repair_arc_gaps, write_dimension
from cad_recovery.native_dimension_recovery_v2 import extend_dimensions, local_dimensions, recover, source_mask


def test_radial_annotation_keeps_its_anchor_arc():
    ink = np.zeros((220, 260), dtype=np.uint8)
    cv2.circle(ink, (100, 100), 40, 255, 2)
    cv2.line(ink, (140, 100), (199, 100), 255, 1)
    polygon = [[140, 100], [155, 95], [155, 105]]
    cv2.fillConvexPoly(ink, np.asarray(polygon, np.int32), 255)
    doc = ezdxf.new('R2010')
    doc.layers.new('DIMENSIONS_DRAFT')
    contour = doc.modelspace().add_arc((100, 119), 40, -30, 30)
    annotations = dict(heads=[dict(id='left', tip_px=[140, 100], direction=[-1, 0], polygon_px=polygon)],
                       lines=[dict(id='text', raw='R40', polygon_px=[[179, 80], [205, 80], [205, 95], [179, 95]])])
    [proposal] = candidates(ink > 0, annotations, doc)
    assert proposal['kind'] == 'radius'
    assert proposal['text'] == '40'
    mask, moved = annotation_mask(doc, [proposal], ink)
    assert not moved and not mask[100, 140] and mask[100, 149]
    doc.appids.new('CADRECOVERY_ANNOTATION')
    result = write_dimension(doc, proposal, len(ink), {})
    dimension = doc.entitydb[result['handle']]
    assert dimension.dimtype == 4 and dimension.dxf.text == 'R40'
    assert dimension_source(dimension) == contour.dxf.handle
    assert dimension.get_measurement() == 40
    assert len(doc.modelspace().query('ARC')) == 1
    assert not doc.audit().errors


def test_annotation_source_mask_keeps_a_raster_only_crossing():
    ink = np.zeros((101, 101), dtype=np.uint8)
    cv2.line(ink, (10, 50), (90, 50), 255, 1)
    cv2.line(ink, (50, 20), (50, 80), 255, 1)
    points = np.column_stack((np.arange(10, 91), np.full(81, 50)))
    proposal = dict(paths=[points], heads=[],
                    label=dict(polygon=[[24, 34], [33, 34], [33, 44], [24, 44]]))
    mask, moved = annotation_mask(ezdxf.new('R2010'), [proposal], ink)
    assert not moved and mask[50, 25] and not mask[50, 50]


def test_outside_diameter_keeps_arrows_on_both_contacts_after_saving():
    doc = ezdxf.new('R2010', setup=True)
    raw, _, _, _ = apply(doc, [dict(op='add', type='DIMENSION', props=dict(
        kind='diameter', a=[100, 100], b=[140, 100], position=[165, 100], text='<>',
        arrow_size=7, text_height=8))])
    parsed = read_dxf(raw)
    [original] = parsed.modelspace().query('DIMENSION')
    edited, _, _, _ = apply(parsed, [dict(op='update', id=original.dxf.handle,
                                          props={'position': [40, 100]})])
    for data in (raw, edited):
        [dim] = read_dxf(data).modelspace().query('DIMENSION')
        arrows = [tuple(e.dxf.insert)[:2] for e in dim.virtual_entities() if e.dxftype() == 'INSERT']
        assert sorted(arrows) == [(60, 100), (140, 100)]
        assert dim.get_measurement() == 80


def test_gap_repairs_keep_crossing_and_exclude_thin_extension():
    gray = np.full((201, 201), 255, dtype=np.uint8)
    cv2.ellipse(gray, (100, 100), (75, 75), 0, 0, 60, 0, 3)
    cv2.ellipse(gray, (100, 100), (75, 75), 0, 60, 90, 160, 1)
    cv2.line(gray, (110, 100), (180, 160), 0, 1)
    doc = ezdxf.new('R2010')
    doc.appids.new(APPID)
    model = doc.modelspace()
    arcs = [model.add_arc((100, 100), 75, a, b) for a, b in [(-90, -62), (-60, -26), (-24, 0)]]
    for i, arc in enumerate(arcs):
        _provenance(arc, dict(id=str(i), source_members=[dict(id=i)], path_ids=[str(i)],
                              kind='arc', role=255), 'source')
    crossing = model.add_line((110, 100), (180, 40))
    [repair] = repair_arc_gaps(doc, gray < 175, gray)
    assert repair['handle'] == arcs[1].dxf.handle
    assert arcs[1].dxf.end_angle == 0
    assert arcs[0].is_alive and crossing.is_alive
    assert read_provenance(arcs[1])['source_members'] == [{'id': 1}, {'id': 2}]


def test_radius_snaps_a_damaged_tip_to_the_supported_arc():
    ink = np.zeros((220, 260), dtype=np.uint8)
    cv2.ellipse(ink, (100, 100), (40, 40), 0, -50, 50, 255, 2)
    cv2.line(ink, (148, 100), (201, 100), 255, 1)
    polygon = np.array([[144, 100], [164, 95], [164, 105]])
    cv2.fillConvexPoly(ink, polygon, 255)
    ink[98:103, 143:150] = 0
    doc = ezdxf.new('R2010')
    arc = doc.modelspace().add_arc((100, 119), 40, -50, 50)
    observations = dict(heads=[dict(id='damaged', tip_px=[144, 100], direction=[-1, 0],
                                    polygon_px=polygon.tolist())], lines=[dict(
        id='radius', raw='R40', polygon_px=[[179, 80], [205, 80], [205, 95], [179, 95]])])
    assert candidates(ink > 0, observations, doc) == []
    [result] = recover(255 - ink, ink > 0, observations, doc, recognize=None)
    assert result['kind'] == 'radius' and result['anchor_handle'] == arc.dxf.handle
    np.testing.assert_allclose(result['anchors'][1], [140, 100])


def test_transverse_ink_crossing_a_filled_head_is_preserved():
    ink = np.zeros((101, 101), dtype=np.uint8)
    cv2.line(ink, (10, 50), (86, 50), 255, 1)
    cv2.line(ink, (24, 27), (24, 73), 255, 1)
    polygon = np.array([[10, 50], [30, 45], [30, 55]])
    cv2.fillConvexPoly(ink, polygon, 255)
    proposal = dict(paths=[np.column_stack((np.arange(10, 87), np.full(77, 50)))],
                    heads=[dict(polygon=polygon, tip=polygon[0], direction=np.array([-1, 0]), length=20)],
                    label=dict(polygon=[[60, 35], [73, 35], [73, 44], [60, 44]]))
    mask, moved = source_mask(ezdxf.new('R2010'), [proposal], ink)
    assert not moved
    assert not mask[49:52, 24].any()
    assert mask[50, 30] and mask[50, 60]


def test_local_reading_requires_agreement_with_independent_scale():
    gray = np.full((150, 200), 255, np.uint8)
    cv2.line(gray, (30, 75), (170, 75), 0)
    for x in (30, 170):
        cv2.line(gray, (x, 75), (x, 120), 0)
    cv2.putText(gray, '20', (83, 68), cv2.FONT_HERSHEY_SIMPLEX, .7, 0, 2)
    heads = [dict(id=str(x), tip=np.array([x, 75]), direction=np.array([direction, 0]), length=22)
             for x, direction in ((30, -1), (170, 1))]
    args = (gray, gray < 205, heads, 7)
    [result] = local_dimensions(*args, lambda pixels: ('20', .99), np.empty((0, 2, 2)))
    assert result['text'] == '20'
    assert result['label']['local_ocr']['scale_relative_error'] == 0
    assert list(local_dimensions(*args, lambda pixels: ('70', .99), np.empty((0, 2, 2)))) == []


def test_extension_fragments_are_archived_without_hiding_the_main_contour():
    raw = np.zeros((160, 180), np.uint8)
    doc = ezdxf.new('R2010', setup=True)
    for layer in ('THIN_GEOMETRY_DRAFT', 'EXTENSION_LINES_CV', 'DIMENSIONS_DRAFT'):
        doc.layers.new(layer)
    doc.appids.new('CADRECOVERY_ANNOTATION')
    model = doc.modelspace()
    contour = model.add_line((35, 145), (35, 109), dxfattribs={'layer': 'THIN_GEOMETRY_DRAFT'})
    foots = [np.array([35, 50]), np.array([135, 50])]
    tips = [np.array([35, 100]), np.array([135, 100])]
    heads = []
    archived = []
    for foot, tip, sign in zip(foots, tips, (-1, 1)):
        x = int(tip[0])
        cv2.line(raw, (x, 50), (x, 112), 255, 1)
        polygon = np.array([tip, tip + [-sign * 18, -4], tip + [-sign * 18, 4]])
        cv2.fillConvexPoly(raw, polygon, 255)
        heads.append(dict(id=str(x), tip=tip, direction=np.array([sign, 0]), polygon=polygon, length=18))
        archived.extend((model.add_line((x, 108), (x, 60), dxfattribs={'layer': 'EXTENSION_LINES_CV'}),
                         model.add_line((x, 58), (x, 47), dxfattribs={'layer': 'THIN_GEOMETRY_DRAFT'})))
    cv2.line(raw, (35, 100), (135, 100), 255, 1)
    span = lambda a, b: np.linspace(a, b, int(np.linalg.norm(b - a)) + 1)
    proposal = dict(kind='linear', text='20', angle=0, position=np.array([85, 100]), anchors=foots, heads=heads,
                    paths=[span(*tips), *(span(tip, foot) for tip, foot in zip(tips, foots))],
                    label=dict(id='linear', text='20', height=14, polygon=[[74, 83], [97, 83], [97, 97], [74, 97]]))
    extend_dimensions(raw > 0, [proposal])
    _, moved = source_mask(doc, [proposal], raw)
    assert set(moved) == {entity.dxf.handle for entity in archived}
    assert all(doc.layers.get(entity.dxf.layer).is_off() for entity in archived)
    assert contour.dxf.layer == 'THIN_GEOMETRY_DRAFT'
    record = write_dimension(doc, proposal, raw.shape[0], {})
    assert doc.entitydb[record['handle']].override().get('dimexe') == 12


def test_diameter_shelf_owns_the_stem_and_keeps_both_arrows_on_reload():
    raw = np.zeros((170, 270), np.uint8)
    cv2.line(raw, (60, 40), (180, 130), 255, 1)
    cv2.line(raw, (180, 130), (236, 130), 255, 1)
    cv2.line(raw, (131, 112), (149, 88), 255, 1)
    label = dict(id='diameter', text='100', height=30, center=np.array([207., 115.]),
                 polygon=np.array([[184, 100], [230, 100], [230, 130], [184, 130]]))
    center, tip = np.array([100., 70.]), np.array([140., 100.])
    heads = [dict(tip=tip, direction=np.array([-.8, -.6]), polygon=np.array([[140, 100], [149, 108], [151, 105]]),
                  length=16, id='arrow')]
    proposal = dict(kind='diameter', anchors=[center, tip], position=tip, paths=[np.linspace([60., 40.], tip, 101)],
                    label=label, text='100', heads=heads)
    disconnected = raw.copy()
    disconnected[:, 152:172] = 0
    assert observed_shelf(disconnected > 0, proposal) is None
    [result] = recover_shelves(raw > 0, [proposal])
    np.testing.assert_allclose(result['position'], [180, 130])
    assert result['shelf_length'] == 56

    doc = ezdxf.new('R2010', setup=True)
    doc.layers.new('THIN_GEOMETRY_DRAFT')
    doc.layers.new('DIMENSIONS_DRAFT')
    doc.appids.new('CADRECOVERY_ANNOTATION')
    model = doc.modelspace()
    stem = model.add_line((144, 66), (176, 42), dxfattribs={'layer': 'THIN_GEOMETRY_DRAFT'})
    crossing = model.add_line((131, 57), (149, 81), dxfattribs={'layer': 'THIN_GEOMETRY_DRAFT'})
    _, archived = source_mask(doc, [result], raw)
    assert archived == [stem.dxf.handle]
    assert crossing.dxf.layer == 'THIN_GEOMETRY_DRAFT'
    record = write_dimension(doc, result, len(raw), {})
    raw_dxf, _, _, _ = apply(doc, [dict(op='update', id=record['handle'], props={'text': '100*'})])
    reopened = read_dxf(raw_dxf)
    [dimension] = reopened.modelspace().query('DIMENSION')
    assert dimension_fields(dimension)['shelf_length'] == 56
    assert dimension.override().get('dimtoh') == 1
    assert dimension.get_measurement() == 100
    virtual = list(dimension.virtual_entities())
    assert sum(e.dxftype() == 'INSERT' for e in virtual) == 2
    [text] = [e for e in virtual if e.dxftype() == 'MTEXT']
    assert text.get_rotation() == 0 and text.text == '%%c100*'


def test_shelf_can_lie_above_the_circle_center():
    raw = np.zeros((170, 270), np.uint8)
    cv2.line(raw, (140, 90), (180, 60), 255, 1)
    cv2.line(raw, (180, 60), (236, 60), 255, 1)
    label = dict(height=30, center=np.array([207., 45.]),
                 polygon=np.array([[184, 30], [230, 30], [230, 60], [184, 60]]))
    proposal = dict(anchors=[np.array([100., 120.]), np.array([140., 90.])], label=label,
                    heads=[dict(length=16)])
    elbow, end = observed_shelf(raw > 0, proposal)
    np.testing.assert_allclose(elbow, [180, 60])
    np.testing.assert_allclose(end, [236, 60])
