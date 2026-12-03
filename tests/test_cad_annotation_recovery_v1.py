import cv2
import ezdxf
import numpy as np

from cad_recovery.cad_editor_geometry_v1 import apply, dimension_source, read_dxf
from cad_recovery.cad_object_export_v2 import APPID, _provenance, read_provenance
from cad_recovery.native_dimension_recovery_v1 import annotation_mask, candidates, repair_arc_gaps, write_dimension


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
