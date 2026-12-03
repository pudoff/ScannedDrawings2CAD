import io
from pathlib import Path
from types import SimpleNamespace

import ezdxf
from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw
import pytest

from cad_recovery import cad_editor_geometry_v1 as cad
from cad_recovery import cad_editor_learning_v1 as learning


def op(kind, /, **props):
    return dict(op='add', type=kind, props=props)


def data_of(doc):
    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode()


def test_annotation_font_and_linetype_scale_survive_export():
    doc = ezdxf.new('R2010')
    doc.header['$LTSCALE'] = 2.
    doc.modelspace().add_line((0, 0), (40, 0), dxfattribs={'ltscale': .5})
    label = 'Деталь №1 ⌀58 ±2°'
    raw, _, _, _ = cad.apply(doc, [
        op('TEXT', insert=[0, 10], height=3, text=label),
        op('MTEXT', insert=[0, 20], char_height=3, text=label),
        op('MULTILEADER', vertices=[[5, 5], [15, 20]], insert=[25, 20], char_height=3, text=label),
        op('DIMENSION', kind='linear', a=[0, 0], b=[40, 0], position=[20, -10], text='Деталь <>'),
    ])
    exported = cad.read_dxf(raw)
    drawing = cad.describe(exported)
    assert drawing['linetype_scale'] == 2.
    assert drawing['entities'][0]['linetype_scale'] == .5
    for entity in drawing['entities'][1:4]:
        assert entity['props']['text'] == label
    space = exported.modelspace()
    for entity in space.query('TEXT MTEXT'):
        assert exported.styles.get(entity.dxf.style).dxf.font == cad.TEXT_FONT
    leader, = space.query('MULTILEADER')
    assert exported.entitydb[leader.context.mtext.style_handle].dxf.font == cad.TEXT_FONT
    dimension, = space.query('DIMENSION')
    assert dimension.override()['dimtxsty'] == cad.TEXT_STYLE
    font_path = Path(cad.__file__).with_name('cad_editor_assets_v1') / cad.TEXT_FONT
    with TTFont(font_path) as font:
        assert set(map(ord, label)) <= font.getBestCmap().keys()
    line, = space.query('LINE')
    raw, _, _, _ = cad.apply(exported, [
        dict(op='update', id=line.dxf.handle, attrs={'linetype_scale': 20}),
    ])
    assert cad.read_dxf(raw).modelspace().query('LINE')[0].dxf.ltscale == 20


def test_download_font_variants_preserve_native_annotations():
    doc = ezdxf.new('R2010')
    doc.styles.new('native-service', dxfattribs={'font': 'cambria.ttc'})
    doc.styles.new('inclined', dxfattribs={'font': cad.OBLIQUE_TEXT_FONT})
    doc.styles.new('custom', dxfattribs={'font': 'project.shx'})
    model = doc.modelspace()
    label = 'Деталь №1 ⌀58 ±2°'
    text = model.add_text(label, dxfattribs={'style': 'inclined'})
    custom = model.add_text(label, dxfattribs={'style': 'custom'})
    multi = model.add_mtext(r'Диаметр \U+2300', dxfattribs={'style': 'native-service'})
    raw, _, _, _ = cad.apply(doc, [
        op('MULTILEADER', vertices=[[5, 5], [15, 20]], insert=[25, 20], char_height=3, text=label),
        op('DIMENSION', kind='linear', a=[0, 0], b=[20, 0], position=[10, -10], text='<>'),
    ])
    packed, font_files = cad.dxf_with_bundled_fonts(raw)
    assert set(font_files) == {cad.TEXT_FONT, cad.OBLIQUE_TEXT_FONT}
    archive_doc = cad.read_dxf(packed)
    assert archive_doc.styles.get('native-service').dxf.font == cad.TEXT_FONT
    assert archive_doc.entitydb[text.dxf.handle].dxf.text == label
    exported = cad.read_dxf(cad.windows_dxf(raw))
    assert {s.dxf.font for s in exported.styles if s.dxf.name != 'Standard'} == {cad.WINDOWS_TEXT_FONT, 'project.shx'}
    assert exported.entitydb[text.dxf.handle].dxf.text == label.replace('⌀', '∅')
    assert exported.entitydb[text.dxf.handle].dxf.oblique == 15.
    assert exported.entitydb[custom.dxf.handle].dxf.text == label
    assert exported.entitydb[multi.dxf.handle].text == 'Диаметр ∅'
    [leader] = exported.modelspace().query('MULTILEADER')
    assert leader.context.mtext.default_content == label.replace('⌀', '∅')
    [dim] = exported.modelspace().query('DIMENSION')
    assert dim.dxf.text == '<>' and dim.get_measurement() == 20
    assert not exported.audit().errors


@pytest.mark.parametrize(('kind', 'expected'), [('radius', 'R0.55'), ('diameter', 'Ø1.1')])
def test_radial_measurement_uses_calibrated_scale(kind, expected):
    raw, _, _, _ = cad.apply(ezdxf.new('R2010'), [
        op('DIMENSION', kind=kind, a=[0, 0], b=[10, 0], position=[22, 12], text='<>', factor=.055),
    ])
    reopened = cad.read_dxf(raw)
    [dimension] = reopened.modelspace().query('DIMENSION')
    reopened.dimstyles.get(dimension.dxf.dimstyle).dxf.dimrnd = 0.
    raw, _, _, _ = cad.apply(reopened, [
        dict(op='update', id=dimension.dxf.handle, props={'position': [25, 13]}),
    ])
    [entity] = cad.describe(cad.read_dxf(raw))['entities']
    assert entity['props']['factor'] == .055
    assert [path['text'] for path in entity['paths'] if 'text' in path] == [expected]


@pytest.mark.parametrize(('kind', 'props'), [
    ('LINE', dict(start=[1, 2], end=[10, 20])),
    ('ARC', dict(center=[5, 5], radius=4, start_angle=300, end_angle=45)),
    ('ELLIPSE', dict(center=[4, 5], major_axis=[5, 2], ratio=.6, start_param=0, end_param=6.283185307179586)),
    ('CIRCLE', dict(center=[4, 5], radius=2)),
    ('TEXT', dict(insert=[1, 2], text='Контур ⌀20', height=2, width=.6, rotation=30)),
    ('MTEXT', dict(insert=[1, 2], text='Лист ±2\n{A} \\P', char_height=2, width=30, rotation=5)),
    ('POINT', dict(location=[3, 9])),
    ('LWPOLYLINE', dict(vertices=[[1, 2, .3, .4, .5], [4, 4], [10, 3]], closed=True)),
    ('SOLID', dict(vertices=[[1, 2], [1, 5], [5, 5], [7, 2]])),
    ('LEADER', dict(vertices=[[1, 2], [2, 3], [3, 3]])),
    ('HATCH', dict(vertices=[[1, 2], [2, 5], [6, 5]], scale=2)),
    ('SPLINE', dict(vertices=[[1, 2], [2, 5], [4, 6], [6, 5]])),
])
def test_create_roundtrip_and_visualize(kind, props):
    raw, [handle], removed, _ = cad.apply(ezdxf.new('R2007'), [op(kind, **props)])
    doc = cad.read_dxf(raw)
    [item] = cad.describe(doc)['entities']
    assert removed == []
    assert item['type'] == kind and item['id'] == handle
    assert item['paths']
    assert not doc.audit().errors
    if 'text' in props:
        assert item['props']['text'] == props['text']
    if kind == 'HATCH':
        raw, _, _, _ = cad.apply(doc, [dict(op='update', id=handle,
                                        props=dict(vertices=[[2, 3], [4, 7], [7, 5]], scale=1.5))])
        [saved] = cad.describe(cad.read_dxf(raw))['entities']
        assert saved['props']['vertices'][0] == [2, 3]
        assert saved['props']['scale'] == 1.5


@pytest.mark.parametrize(('kind', 'measure'), [('linear', 20), ('aligned', 20), ('radius', 20),
    ('diameter', 40), ('angular', 90), ('arc_length', np.pi * 10),
    ('ordinate_x', None), ('ordinate_y', None)])
def test_native_dimensions_rebuild_geometry(kind, measure):
    props = dict(kind=kind, a=[10, 10], b=[30, 10], position=[25, 29], text='<>')
    if kind in ('angular', 'arc_length'):
        props['c'] = [10, 30]
    doc = ezdxf.new('R2007', setup=True)
    data, [handle], _, _ = cad.apply(doc, [op('DIMENSION', **props)])
    parsed = cad.read_dxf(data)
    [row] = cad.describe(parsed)['entities']
    assert row['props']['kind'] == kind and row['paths']
    entity = parsed.entitydb[handle]
    assert entity.dxftype() == ('ARC_DIMENSION' if kind == 'arc_length' else 'DIMENSION')
    if measure is not None and kind != 'arc_length':
        assert entity.get_measurement() == pytest.approx(measure)
    data, [new], removed, _ = cad.apply(parsed, [dict(op='update', id=handle, props={'text': 'Проверено <>'})])
    [saved] = cad.describe(cad.read_dxf(data))['entities']
    assert saved['id'] == new and removed == [handle]
    assert saved['props']['a'] == pytest.approx(row['props']['a'])
    assert saved['props']['b'] == pytest.approx(row['props']['b'])
    assert 'Проверено' in saved['props']['text']
    if kind in ('linear', 'aligned'):
        assert any(p.get('text') == 'Проверено 20' for p in saved['paths'])


@pytest.mark.parametrize(('kind', 'label'), [('angular', '180°'), ('arc_length', '31.42')])
def test_semicircle_annotation_is_one_native_editable_dimension(kind, label):
    raw, _, _, _ = cad.apply(ezdxf.new('R2007', setup=True), [
        op('DIMENSION', kind=kind, a=[0, 0], b=[10, 0], c=[-10, 0], position=[0, 15])])
    doc = cad.read_dxf(raw)
    [row] = cad.describe(doc)['entities']
    assert row['type'] == ('ARC_DIMENSION' if kind == 'arc_length' else 'DIMENSION')
    assert any(label in p.get('text', '') for p in row['paths'])
    assert not doc.audit().errors


def test_linear_dimension_keeps_two_arrows_and_updates_automatic_value():
    props = dict(kind='linear', a=[10, 10], b=[35, 10], position=[10, 25], angle=0, text='<>',
                 factor=.8, text_height=3, arrow_size=4)
    raw, [handle], _, _ = cad.apply(ezdxf.new('R2007', setup=True), [op('DIMENSION', **props)])
    for value, displayed in ((25, '20'), (30, '24')):
        doc = cad.read_dxf(raw)
        [dimension] = doc.modelspace().query('DIMENSION')
        assert dimension.get_measurement() == pytest.approx(value)
        assert dimension.dxf.text == '<>'
        assert [e.dxf.name for e in dimension.virtual_entities() if e.dxftype() == 'INSERT'] == ['_CLOSEDFILLED'] * 2
        [row] = cad.describe(doc)['entities']
        assert row['props']['factor'] == .8
        assert any(p.get('text') == displayed and p['height'] == 3 for p in row['paths'])
        if value == 25:
            raw, _, _, _ = cad.apply(doc, [dict(op='update', id=handle, props={'b': [40, 10]})])


def test_angular_dimension_edits_text_and_arrow_size_as_one_object():
    props = dict(kind='angular', a=[0, 0], b=[100, 0], c=[50, 86.6025403784], position=[160, 70],
                 text='<>', text_height=16, arrow_size=14)
    raw, [handle], _, _ = cad.apply(ezdxf.new('R2007', setup=True), [op('DIMENSION', **props)])
    raw, _, _, _ = cad.apply(cad.read_dxf(raw), [
        dict(op='update', id=handle, props={'text_height': 20, 'arrow_size': 18})])
    drawing = cad.read_dxf(raw)
    [dimension] = drawing.modelspace().query('DIMENSION')
    [entity] = cad.describe(drawing)['entities']
    assert dimension.get_measurement() == pytest.approx(60)
    assert entity['props']['arrow_size'] == 18
    assert sum(bool(path.get('fill')) for path in entity['paths']) == 2
    assert any(path.get('height') == 20 and path.get('text') == '60°' for path in entity['paths'])


@pytest.mark.parametrize(('kind', 'label', 'expected'), [
    ('radius', 'R<>', 'R20'),
    ('radius', '20', 'R20'),
    ('diameter', '⌀<> H7', 'Ø40 H7'),
    ('diameter', '40 H7', 'Ø40 H7'),
    ('angular', '<>°', '60°'),
    ('angular', '60', '60°'),
    ('arc_length', '⌒<>', '20.94'),
])
def test_dimension_sign_is_preserved_in_native_dxf(kind, label, expected):
    props = dict(kind=kind, a=[0, 0], b=[20, 0], c=[10, 17.3205080757],
                 position=[60, 40], text=label)
    raw, _, _, _ = cad.apply(ezdxf.new('R2007', setup=True), [op('DIMENSION', **props)])
    drawing = cad.read_dxf(raw)
    [dimension] = drawing.modelspace()
    [entity] = cad.describe(drawing)['entities']
    assert any(path.get('text') == expected for path in entity['paths'])
    if kind == 'arc_length':
        assert dimension.override().get('dimarcsym') == 1
        label_arc = min(dimension.get_geometry_block().query('ARC'), key=lambda arc: arc.dxf.radius)
        assert label_arc.dxf.radius == pytest.approx(entity['props']['text_height'] * .42)
    assert not drawing.audit().errors


def test_text_leader_is_one_editable_native_entity():
    props = dict(vertices=[[5, 7], [18, 17]], insert=[27, 18], char_height=4,
                 rotation=15, text='Отверстие\nМ12')
    data, [handle], _, _ = cad.apply(ezdxf.new('R2007', setup=True), [op('MULTILEADER', **props)])
    doc = cad.read_dxf(data)
    [item] = cad.describe(doc)['entities']
    assert item['type'] == 'MULTILEADER' and item['props']['text'] == props['text']
    assert item['props']['rotation'] == pytest.approx(15)
    assert item['props']['vertices'] == [[5, 7], [18, 17]]
    assert any(path.get('text') == props['text'] for path in item['paths'])
    assert any(path.get('points') for path in item['paths'])
    data, [replacement], [removed], _ = cad.apply(doc, [
        dict(op='update', id=handle, props={'text': 'М16', 'insert': [33, 22]})])
    [item] = cad.describe(cad.read_dxf(data))['entities']
    assert removed == handle and item['id'] == replacement
    assert item['props']['text'] == 'М16' and item['props']['insert'] == [33, 22]
    assert item['props']['vertices'] == [[5, 7], [18, 17]]


@pytest.mark.parametrize(('kind', 'source', 'changes', 'before', 'after'), [
    ('aligned', op('LINE', start=[5, 6], end=[25, 6]), {'end': [45, 6]}, 20, 40),
    ('radius', op('CIRCLE', center=[5, 6], radius=20), {'radius': 40}, 20, 40),
])
def test_linked_measurement_follows_geometry_and_detaches_when_source_is_removed(kind, source, changes, before, after):
    source['client_id'] = 'new-1'
    sized = op('DIMENSION', kind=kind, a=[5,6], b=[25,6], position=[35,22], text='<>', source='new-1')
    raw, _, _, _ = cad.apply(ezdxf.new('R2007', setup=True), [sized, source])
    drawing = cad.read_dxf(raw)
    target, = drawing.modelspace().query(source['type'])
    [initial] = drawing.modelspace().query('DIMENSION')
    assert initial.get_measurement() == pytest.approx(before)
    assert cad.dimension_source(initial) == target.dxf.handle
    raw, _, _, _ = cad.apply(drawing, [dict(op='update', id=target.dxf.handle, props=changes)])
    drawing = cad.read_dxf(raw)
    updated, = drawing.modelspace().query('DIMENSION')
    target, = drawing.modelspace().query(source['type'])
    assert updated.get_measurement() == pytest.approx(after)
    assert cad.dimension_source(updated) == target.dxf.handle
    raw, _, _, _ = cad.apply(drawing, [dict(op='delete', id=target.dxf.handle)])
    final, = cad.read_dxf(raw).modelspace().query('DIMENSION')
    assert cad.dimension_source(final) is None
    assert final.get_measurement() == pytest.approx(after)


def test_layer_style_delete_and_unmodified_native_data():
    d = ezdxf.new('R2007')
    m = d.modelspace()
    line = m.add_line((10, 20), (30, 20))
    other = m.add_lwpolyline([(3, 4, .25), (5, 6, 0)], format='xyb')
    counter = m.add_circle((9, 7), 3)
    d.layers.new('RESIDUAL')
    d.layers.get('RESIDUAL').off()
    residual = m.add_solid([(0,0), (1,0), (0,1)], dxfattribs={'layer': 'RESIDUAL'})
    d.appids.new('TEST')
    other.set_xdata('TEST', [(1000, 'original')])
    handle, poly, old, solid = [x.dxf.handle for x in (line, other, counter, residual)]
    before = data_of(d)
    result, touched, deleted, role_touched = cad.apply(cad.read_dxf(before), [
        dict(op='update', id=handle, attrs={'layer': 'AXES_CV', 'lineweight': 18}, props={'end': [24, 30]}),
        dict(op='delete', id=old)])
    parsed = cad.read_dxf(result)
    assert touched == [handle] and deleted == [old] and role_touched == [handle]
    assert parsed.entitydb[handle].dxf.end.xyz == (24, 30, 0)
    assert parsed.layers.get('AXES_CV').dxf.linetype == 'CENTER'
    assert parsed.entitydb[handle].dxf.lineweight == 18
    assert parsed.entitydb[poly].get_points('b') == [(np.float64(.25),), (np.float64(0),)]
    assert parsed.entitydb[poly].get_xdata('TEST')[0].value == 'original'
    assert parsed.layers.get('RESIDUAL').is_off() and parsed.entitydb[solid].dxftype() == 'SOLID'
    assert len(cad.read_dxf(before).modelspace()) == 4
    with pytest.raises(ValueError):
        cad.apply(cad.read_dxf(before), [dict(op='update', id=handle, props={'start': [float('nan'), 0]})])


def test_linetype_presets_and_original_custom_pattern_are_exported():
    document = ezdxf.new('R2007')
    document.linetypes.new('PROJECT_PATTERN', dxfattribs={'pattern': [15, 9, -3, 0, -3]})
    names = [*cad.LINE_TYPES, 'PROJECT_PATTERN', 'CONTINUOUS', 'BYLAYER']
    edits = [dict(op('LINE', start=[0, row], end=[50, row]), attrs={'linetype': name})
             for row, name in enumerate(names)]
    raw, _, _, _ = cad.apply(document, edits)
    result = cad.describe(cad.read_dxf(raw))
    assert [e['linetype'] for e in result['entities']] == names
    for name in [*cad.LINE_TYPES, 'PROJECT_PATTERN']:
        assert sum(result['linetypes'][name]['pattern']) > 0


def test_exported_hatch_with_hole_and_curved_boundary_can_be_edited():
    doc = ezdxf.new('R2007')
    hatch = doc.modelspace().add_hatch()
    hatch.set_pattern_fill('ANSI31', scale=1, angle=15)
    hatch.paths.add_polyline_path([(0, 0, .1), (20, 0), (20, 20), (0, 20)], is_closed=True, flags=1)
    hatch.paths.add_polyline_path([(5, 5), (5, 8), (8, 8), (8, 5)], is_closed=True, flags=0)
    [entity] = cad.describe(doc)['entities']
    loops = entity['props']['boundaries']
    loops[1][0][0] = 6.
    raw, _, _, _ = cad.apply(doc, [dict(op='update', id=entity['id'], props={
        'boundaries': loops, 'scale': 2, 'pattern_angle': 30})])
    saved = cad.read_dxf(raw)
    [hatch] = saved.modelspace().query('HATCH')
    assert [loop.path_type_flags for loop in hatch.paths] == [3, 2]
    assert hatch.paths.paths[0].vertices[0] == (0., 0., .1)
    assert hatch.paths.paths[1].vertices[0] == (6., 5., 0.)
    assert hatch.dxf.pattern_scale == 2 and hatch.dxf.pattern_angle == 30
    assert not saved.audit().errors


def test_angled_annotation_text_strokes_and_dimension_can_be_deleted():
    doc = ezdxf.new('R2007')
    raw, _, _, _ = cad.apply(doc, [
        op('TEXT', insert=[5, 5], text='⌀10', height=4, rotation=35),
        op('LINE', start=[5, 4], end=[15, 11]),
        op('DIMENSION', kind='diameter', a=[12, 10], b=[17, 10], position=[22, 18], text='<>'),
        op('CIRCLE', center=[12, 10], radius=5)])
    doc = cad.read_dxf(raw)
    ids = [e.dxf.handle for e in doc.modelspace() if e.dxftype() != 'CIRCLE']
    raw, _, removed, _ = cad.apply(doc, [dict(op='delete', id=handle) for handle in ids])
    saved = cad.read_dxf(raw)
    assert sorted(ids) == removed
    [remaining] = saved.modelspace()
    assert remaining.dxftype() == 'CIRCLE' and remaining.dxf.radius == 5
    assert not saved.audit().errors


def test_learning_corrects_thick_and_thin_without_label_in_features(tmp_path):
    image = Image.new('L', (220, 80), 255)
    draw = ImageDraw.Draw(image)
    draw.line((10, 20, 190, 20), fill=0, width=5)
    draw.line((10, 40, 190, 40), fill=0, width=1)
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    ink = learning.raster_ink(buffer.getvalue())
    mapping = np.eye(3)
    thick = learning.features([[15, 20], [185, 20]], mapping, ink)
    thin = learning.features([[15, 40], [185, 40]], mapping, ink)
    assert thick and thin and thick != thin
    assert learning.features([[20, 65], [200, 65]], mapping, ink) is None
    training = [(thick, 'PART_CV', 'CAD_THIN'), (thin, 'CAD_THIN', 'PART_CV')] * 20
    model = learning.fit(training)
    measured = learning.qualify(model, None, training)
    assert measured['qualified'] and measured['candidate']['macro_f1'] == 1
    assert not learning.qualify(model, model, training)['qualified']
    assert learning.fit(training[:1]) is None
    doc = ezdxf.new('R2007')
    doc.layers.new('FRAME_CV')
    doc.layers.new('PART_CV')
    doc.modelspace().add_line((15,40), (185,40), dxfattribs={'layer': 'FRAME_CV'})
    contour = doc.modelspace().add_line((15,40), (185,40), dxfattribs={'layer': 'PART_CV'})
    source = tmp_path/'source.png'
    raw = buffer.getvalue()
    source.write_bytes(raw)
    from cad_recovery.cad_editor_store_v1 import digest
    found = learning.suggestions(doc, dict(dxf_to_source=mapping, raster=dict(
        path='source.png', size_bytes=len(raw), sha256=digest(raw))), model,
        SimpleNamespace(path=lambda name: tmp_path/name))
    assert len(found) == 1 and found[0]['id'] == contour.dxf.handle and found[0]['layer'] == 'CAD_THIN'
    groups = [str(n) for n in range(100)]
    assert {learning.split(g) for g in groups} == {'train', 'validation', 'test'}
    assert [learning.dpi_bucket(v) for v in (None, 120, 200, 300)] == ['unknown', '<150', '150–299', '300+']


def test_holdout_measures_roles_on_original_geometry(tmp_path):
    from cad_recovery.cad_editor_store_v1 import digest

    doc = ezdxf.new('R2007')
    doc.layers.new('GEOMETRY_DRAFT')
    stable = doc.modelspace().add_line((10, 20), (110, 20), dxfattribs={'layer': 'GEOMETRY_DRAFT'})
    moved = doc.modelspace().add_line((10, 40), (110, 40), dxfattribs={'layer': 'GEOMETRY_DRAFT'})
    original = data_of(doc)
    image = Image.new('L', (140, 100), 255)
    pen = ImageDraw.Draw(image)
    for y in (20, 40, 50, 70):
        pen.line((10, y, 110, y), fill=0, width=3)
    raster = io.BytesIO()
    image.save(raster, format='PNG')

    def put(name, data):
        (tmp_path/name).write_bytes(data)
        return dict(path=name, size_bytes=len(data), sha256=digest(data))

    raw, _, _, labeled = cad.apply(doc, [
        dict(op='update', id=stable.dxf.handle, attrs={'layer': 'PART_CV'}),
        dict(op='update', id=moved.dxf.handle, attrs={'layer': 'CAD_THIN'}, props={'start': [10, 50], 'end': [110, 50]}),
        dict(op('LINE', start=[10, 70], end=[110, 70]), attrs={'layer': 'CAD_THIN'})])
    context = dict(dxf_to_source=np.eye(3), original_dxf=put('original.dxf', original),
                   raster=put('source.png', raster.getvalue()))
    meta = dict(context=context, reviewed=False, role_touched=labeled)
    files = SimpleNamespace(path=lambda name: tmp_path/name)
    train = learning.samples(raw, meta, files, include_new=True)
    [holdout] = learning.samples(raw, meta, files, include_new=False)
    assert len(train) == 3
    assert holdout[1:] == ('PART_CV', 'GEOMETRY_DRAFT')


def test_role_confirmation_requires_matching_geometry_and_layer():
    doc = ezdxf.new('R2010')
    doc.layers.new('PART_CV')
    line = doc.modelspace().add_line((0, 0), (40, 0), dxfattribs={'layer': 'PART_CV'})
    label = doc.modelspace().add_text('old')
    handle = line.dxf.handle
    raw, _, _, roles = cad.apply(doc, [dict(op='update', id=handle, confirm_role=True)])
    assert roles == [handle]
    saved = learning.confirmations(cad.read_dxf(raw), dict(reviewed=True))
    assert set(saved) == {handle}
    meta = dict(role_confirmations=saved)
    edited, _, _, _ = cad.apply(cad.read_dxf(raw), [
        dict(op='update', id=label.dxf.handle, props={'text': 'new'}),
        dict(op='update', id=handle, attrs={'lineweight': 35}),
    ])
    assert learning.confirmations(cad.read_dxf(edited), meta) == saved
    moved, _, _, _ = cad.apply(cad.read_dxf(edited), [dict(op='update', id=handle, props={'end': [41, 0]})])
    assert learning.confirmations(cad.read_dxf(moved), meta) == {}


def test_duplicate_candidates_share_partition_and_exclude_conflicting_strokes():
    groups = learning.canonical_groups([
        dict(source='first', raster='one', first_sequence=1),
        dict(source='second', raster='two', first_sequence=2),
        dict(source='second', raster='one', first_sequence=3),
        dict(source='third', raster='two', first_sequence=4),
    ])
    assert groups == dict(first='first', second='first', third='first')
    empty, complete, partial = [dict(id=i, raster_sha256='one') for i in ('empty', 'complete', 'partial')]
    first = ([0], 'PART_CV', 'CAD_THIN', 'stroke-1', 'A')
    second = ([1], 'PART_CV', 'CAD_THIN', 'stroke-2', 'B')
    conflict = ([1], 'AXES_CV', 'CAD_THIN', 'stroke-2', 'C')
    [(picked, rows)] = learning.select_raster_revisions([(empty, []), (complete, [first, second]),
                                                         (partial, [conflict])])
    assert picked['id'] == 'complete' and rows == [first]
    assert complete['conflicting_labels'] == partial['conflicting_labels'] == 1


def test_native_raster_above_100_megapixels_is_sampled_in_source_coordinates(tmp_path):
    from cad_recovery.cad_editor_store_v1 import digest
    from cad_recovery.png_stream import SIGNATURE, _chunk
    import struct
    import zlib

    width, height, y = 10_001, 10_001, 8200
    white = b'\x00' + b'\xff'*width
    black_stroke = b'\x00' + b'\xff'*8000 + b'\x00'*800 + b'\xff'*(width-8800)
    compressor = zlib.compressobj(1)
    payload = b''.join(compressor.compress(black_stroke if row == y else white) for row in range(height))
    payload += compressor.flush()
    data = SIGNATURE + _chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0))
    data += _chunk(b'IDAT', payload) + _chunk(b'IEND', b'')
    source = tmp_path/'native.png'
    source.write_bytes(data)
    ref = dict(path=source.name, size_bytes=len(data), sha256=digest(data))
    files = SimpleNamespace(path=lambda name: tmp_path/name)
    with learning.page_ink(files, ref, (width, height)) as ink:
        feature = learning.features([[8005, y], [8795, y]], np.eye(3), ink)
        assert feature[5] == feature[14] == 1
        assert learning.features([[8005, y-30], [8795, y-30]], np.eye(3), ink) is None


def test_preview_preserves_text_placement_and_hatch_style_after_edit():
    from ezdxf.enums import TextEntityAlignment

    doc = ezdxf.new('R2010')
    model = doc.modelspace()
    fit = model.add_text('Table', dxfattribs={'height': 5}).set_placement((0, 0), (40, 15),
                                                                       align=TextEntityAlignment.FIT)
    centered = model.add_text('Title').set_placement((8, 10), align=TextEntityAlignment.MIDDLE_CENTER)
    multi = model.add_mtext('Two\\Plines', dxfattribs={'attachment_point': 9})
    hatch = model.add_hatch()
    hatch.set_pattern_fill('ANSI31', angle=35, scale=2)
    hatch.paths.add_polyline_path([(0, 0), (30, 0), (30, 30), (0, 30)], flags=1)
    hatch.paths.add_polyline_path([(10, 10), (20, 10), (20, 20), (10, 20)], flags=0)
    ids = [e.dxf.handle for e in (fit, centered, multi, hatch)]
    raw, _, _, _ = cad.apply(doc, [
        dict(op='update', id=ids[0], props={'insert': [5, 6], 'text': 'Table 2'}),
        dict(op='update', id=ids[2], props={'text': 'Three\nlines'}),
        dict(op='update', id=ids[3], props={'pattern_angle': 55}),
    ])
    described = {e['id']: e for e in cad.describe(cad.read_dxf(raw))['entities']}
    path = described[ids[0]]['paths'][0]
    assert path['alignment'] == 'FIT' and path['at'] == [5, 6] and path['baseline'] == [40, 15]
    assert described[ids[1]]['paths'][0]['alignment'] == 'MIDDLE_CENTER'
    assert described[ids[2]]['paths'][0]['attachment'] == 9
    item = described[ids[3]]
    assert item['props']['hatch_layout']['pattern'][0][0] == pytest.approx(100)
    assert [p['flags'] & 17 for p in item['paths']] == [1, 0]
