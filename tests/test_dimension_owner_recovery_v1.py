"""A source head/text region has one native annotation owner across passes."""

import copy

import cv2
import ezdxf
import numpy as np
import pytest

from cad_recovery.native_annotation_export_v1 import APPID, _dimension, attach, provenance
from cad_recovery.native_dimension_recovery_v1 import candidates, write_dimension
from cad_recovery.native_dimension_recovery_v2 import recover


def dimension_sheet(*, third=False):
    raw = np.zeros((451 if third else 301, 501), np.uint8)
    heads = []
    spans = [(30, 170, 75, '20'), (260, 470, 225, '30')]
    if third:
        spans.append((30, 170, 375, '20'))
    for left, right, y, text in spans:
        cv2.line(raw, (left, y), (right, y), 255, 1)
        for x, direction in ((left, -1), (right, 1)):
            cv2.line(raw, (x, y), (x, y + 45), 255, 1)
            polygon = [[x, y], [x - direction * 18, y - 5], [x - direction * 18, y + 5]]
            cv2.fillConvexPoly(raw, np.array(polygon), 255)
            heads.append(dict(id=f'{x}/{y}', tip_px=[x, y], direction=[direction, 0], polygon_px=polygon))
        cv2.putText(raw, text, (round((left + right) / 2) - 17, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, 255, 2)
    labels = [dict(id='original', raw='20', polygon_px=[[80, 48], [115, 48], [115, 70], [80, 70]]),
              dict(id='second', raw='30', polygon_px=[[345, 198], [380, 198], [380, 220], [345, 220]])]
    observations = dict(heads=heads, lines=labels, binding={'source_pixel_sha256': 'fixture-source'})
    doc = ezdxf.new('R2010', setup=True)
    doc.layers.new('DIMENSIONS_DRAFT')
    doc.appids.new(APPID)
    doc.styles.new('CAD_TEXT_DRAFT', dxfattribs={'font': 'cambria.ttc'})
    return raw, observations, doc


def baseline_dimension(raw, observations, doc):
    [first] = candidates(raw > 0, dict(heads=observations['heads'][:2],
                                     lines=observations['lines'][:1]), doc)
    plan = dict(id='automatic-chain-original', kind='linear',
                points_px=[p.tolist() for p in first['anchors']], placement_px=[100., 75.],
                head_ids=[h['id'] for h in observations['heads'][:2]],
                ocr_line_ids=['original'], evidence_mode='automatic_chain_draft')
    return _dimension(doc, plan, len(raw), observations)


def no_local_ocr(_):
    pytest.fail('A head or text region already owned by a native annotation was read again')


def test_base_dimension_is_not_recreated_by_local_ocr_and_roundtrips(tmp_path):
    raw, annotations, doc = dimension_sheet()
    base, record = baseline_dimension(raw, annotations, doc)
    annotations['consumed_ocr_line_ids'] = ['original']
    [second] = recover(255 - raw, raw > 0, annotations, doc, recognize=no_local_ocr)
    assert second['label']['id'] == 'second'
    write_dimension(doc, second, len(raw), annotations['binding'])
    assert provenance(base) == record
    target = tmp_path / 'dimensions.dxf'
    doc.saveas(target)
    reopened = ezdxf.readfile(target)
    dimensions = list(reopened.modelspace().query('DIMENSION'))
    assert len(dimensions) == 2
    owners = [head for entity in dimensions for head in provenance(entity)['head_ids']]
    assert len(owners) == len(set(owners)) == 4
    assert recover(255 - raw, raw > 0, annotations, reopened, recognize=no_local_ocr) == []
    audit = reopened.audit()
    assert not audit.errors and not audit.fixes


def test_owned_baseline_does_not_block_an_unrelated_local_dimension():
    raw, annotations, doc = dimension_sheet(third=True)
    baseline_dimension(raw, annotations, doc)
    annotations['consumed_ocr_line_ids'] = ['original']
    calls = []

    def recognize(pixels):
        calls.append(pixels.shape)
        return '20', .99

    proposals = recover(255 - raw, raw > 0, annotations, doc, recognize=recognize)
    assert {p['label']['id'] for p in proposals} == {'second', 'local/30/375/170/375'}
    assert len(calls) == 1
    assert {h['id'] for p in proposals for h in p['heads']} == {
        h['id'] for h in annotations['heads'][2:]}


def test_consumed_ocr_polygon_blocks_local_rereading_even_without_head_metadata():
    raw, annotations, doc = dimension_sheet(third=True)
    annotations['consumed_ocr_line_ids'] = ['original']
    calls = []

    def recognize(pixels):
        calls.append(pixels.shape)
        return '20', .99

    proposals = recover(255 - raw, raw > 0, annotations, doc, recognize=recognize)
    assert len(calls) == 1
    assert {p['label']['id'] for p in proposals} == {'second', 'local/30/375/170/375'}


def test_native_leader_owns_source_text_even_if_ocr_assigns_a_new_id():
    raw, annotations, doc = dimension_sheet()
    leader = doc.modelspace().add_leader([(100, 226), (100, 250)])
    attach(leader, dict(id='leader/original', head_ids=[], ocr_line_ids=['original'],
                        binding=annotations['binding']))
    alias = {**annotations['lines'][0], 'id': 'repeated-ocr-original'}
    annotations['lines'].append(alias)
    [second] = candidates(raw > 0, annotations, doc)
    assert second['label']['id'] == 'second'
    assert [p['label']['id'] for p in recover(
        255 - raw, raw > 0, annotations, doc, recognize=no_local_ocr)] == ['second']


@pytest.mark.parametrize('kind', ['dimension', 'leader'])
def test_head_ownership_is_kept_when_the_layer_is_hidden(kind):
    raw, annotations, doc = dimension_sheet()
    if kind == 'dimension':
        entity, _ = baseline_dimension(raw, annotations, doc)
    else:
        entity = doc.modelspace().add_leader([(30, 225), (60, 250)], dxfattribs={'layer': 'DIMENSIONS_DRAFT'})
        attach(entity, dict(id='leader/no-text', head_ids=[annotations['heads'][0]['id']], ocr_line_ids=[]))
    doc.layers.get(entity.dxf.layer).off()
    [second] = recover(255 - raw, raw > 0, annotations, doc, recognize=no_local_ocr)
    assert second['label']['id'] == 'second'


def test_relaxed_radius_pass_cannot_reuse_a_native_leader_head():
    ink = np.zeros((220, 260), dtype=np.uint8)
    cv2.ellipse(ink, (100, 100), (40, 40), 0, -50, 50, 255, 2)
    cv2.line(ink, (148, 100), (201, 100), 255, 1)
    polygon = np.array([[144, 100], [164, 95], [164, 105]])
    cv2.fillConvexPoly(ink, polygon, 255)
    ink[98:103, 143:150] = 0
    doc = ezdxf.new('R2010')
    doc.appids.new(APPID)
    doc.modelspace().add_arc((100, 119), 40, -50, 50)
    annotations = dict(heads=[dict(id='damaged', tip_px=[144, 100], direction=[-1, 0],
                                  polygon_px=polygon.tolist())], lines=[dict(
        id='radius', raw='R40', polygon_px=[[179, 80], [205, 80], [205, 95], [179, 95]])])
    [proposal] = recover(255 - ink, ink > 0, annotations, doc, recognize=None)
    assert proposal['kind'] == 'radius'
    leader = doc.modelspace().add_leader([(144, 119), (201, 119)])
    attach(leader, dict(id='leader/radial', head_ids=['damaged'], ocr_line_ids=[]))
    assert recover(255 - ink, ink > 0, annotations, doc, recognize=None) == []


def test_manual_unannotated_entities_and_plain_text_do_not_claim_all_heads():
    raw, annotations, doc = dimension_sheet()
    doc.modelspace().add_leader([(10, 10), (15, 15)])
    unrelated = doc.modelspace().add_linear_dim(base=(0, 0), p1=(0, 10), p2=(20, 10))
    unrelated.render()
    text = doc.modelspace().add_text('20')
    attach(text, dict(id='ocr/original', ocr_line_id='original', polygon_px=annotations['lines'][0]['polygon_px']))
    assert {p['label']['id'] for p in candidates(raw > 0, annotations, doc)} == {'original', 'second'}


def test_invalid_annotation_provenance_cannot_silently_drop_ownership():
    raw, annotations, doc = dimension_sheet()
    base, _ = baseline_dimension(raw, annotations, doc)
    base.set_xdata(APPID, [(1000, 'changed'), (1000, 'invalid-hash')])
    with pytest.raises(ValueError, match='Annotation provenance differs'):
        recover(255 - raw, raw > 0, annotations, doc, recognize=no_local_ocr)


def test_ownership_from_another_source_is_not_silently_applied():
    raw, annotations, doc = dimension_sheet()
    baseline_dimension(raw, annotations, doc)
    annotations['binding'] = {'source_pixel_sha256': 'another-source'}
    with pytest.raises(ValueError, match='ownership differs from source binding'):
        candidates(raw > 0, annotations, doc)


def test_saved_local_label_polygon_prevents_reuse_after_source_id_changes(tmp_path):
    raw, annotations, doc = dimension_sheet(third=True)
    baseline_dimension(raw, annotations, doc)
    proposals = recover(255 - raw, raw > 0, annotations, doc, recognize=lambda _: ('20', .99))
    local = next(p for p in proposals if 'local_ocr' in p['label'])
    record = write_dimension(doc, local, len(raw), annotations['binding'])
    assert not record['ocr_line_ids']
    assert record['label_polygon_px'] == record['local_ocr']['polygon_px']
    path = tmp_path / 'local-owner.dxf'
    doc.saveas(path)
    reopened = ezdxf.readfile(path)
    assert provenance(reopened.entitydb[record['handle']]) == record
    changed = copy.deepcopy(annotations)
    for head in changed['heads'][4:]:
        head['id'] = 'new/' + head['id']
    [second] = recover(255 - raw, raw > 0, changed, reopened, recognize=no_local_ocr)
    assert second['label']['id'] == 'second'
