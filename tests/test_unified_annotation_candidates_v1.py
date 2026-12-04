"""M3 proposal-only adapter: source ownership, real primitives and no mutation."""
from copy import deepcopy
import hashlib
import json

import cv2
import ezdxf
import numpy as np
import pytest

from cad_recovery import unified_annotation_candidates_v1 as adapter
from cad_recovery.native_annotation_export_v1 import APPID, attach, provenance
from cad_recovery.native_dimension_recovery_v1 import write_dimension
from test_dimension_owner_recovery_v1 import dimension_sheet, baseline_dimension


def sheet(*, third=False):
    raw, annotations, doc = dimension_sheet(third=third)
    raw = cv2.threshold(raw, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    doc.units = 0
    annotations['binding'] = dict(source_pixel_sha256=adapter.array_sha(255 - raw))
    return raw, annotations, doc


def propose(raw, annotations, doc, *, geometry=None, annotation=None, **options):
    source = raw > 0
    geometry = np.zeros_like(source) if geometry is None else geometry
    annotation = np.zeros_like(source) if annotation is None else annotation
    return adapter.propose(dict(gray=255 - raw), annotations, doc,
        residual=source & ~geometry & ~annotation, geometry_owned=geometry,
        annotation_owned=annotation, **options)


def test_new_candidates_are_explicit_and_do_not_mutate_any_inputs():
    raw, annotations, doc = sheet()
    before_doc = adapter.document_digest(doc)
    before_annotations = deepcopy(annotations)
    source = raw > 0
    result = propose(raw, annotations, doc)
    assert len(result['proposals']) == len(result['operations']) == len(result['masks']) == 2
    assert [row['kind'] for row in result['operations']] == ['linear', 'linear']
    assert result['baseline_doc_sha256'] == before_doc == adapter.document_digest(doc)
    assert annotations == before_annotations
    assert result['coverage']['actual_local_ocr_calls'] == 0
    assert result['coverage']['exhaustive'] is False
    assert np.all(result['total_mask'] <= source)
    assert not np.any(result['masks'][0] & result['masks'][1])
    for row, operation, mask in zip(result['proposals'], result['operations'], result['masks'], strict=True):
        assert operation['proposal_sha256'] == adapter.proposal_digest(row)
        assert operation['residual_claim_sha256'] == adapter.array_sha(mask)
        assert operation['residual_pixels'] == int(mask.sum())
        assert not operation['text_transfer']


def test_native_circle_crossing_is_preserved_and_does_not_veto_a_dimension():
    raw, annotations, doc = sheet()
    geometry = np.zeros_like(raw)
    cv2.circle(geometry, (100, 75), 33, 255, 1)
    raw |= geometry
    annotations['binding']['source_pixel_sha256'] = adapter.array_sha(255 - raw)
    circle = doc.modelspace().add_circle((100, len(raw)-1-75), 33)
    before = adapter.document_digest(doc)
    result = propose(raw, annotations, doc, geometry=geometry > 0)
    first = next(op for op in result['operations'] if op['ocr_line_ids'] == ['original'])
    assert first['protected_shared_pixels'] > 0
    assert not np.any(result['total_mask'] & (geometry > 0))
    assert doc.entitydb[circle.dxf.handle] is circle
    assert adapter.document_digest(doc) == before


def test_prolonged_native_shaft_requires_explicit_transfer_without_hiding_line():
    raw, annotations, doc = sheet()
    geometry = np.zeros_like(raw)
    cv2.line(geometry, (65, 75), (135, 75), 255, 1)
    line = doc.modelspace().add_line((65, len(raw)-1-75), (135, len(raw)-1-75))
    before = adapter.document_digest(doc)
    result = propose(raw, annotations, doc, geometry=geometry > 0)
    assert [op['ocr_line_ids'] for op in result['operations']] == [['second']]
    rejection = next(r for r in result['rejections'] if r.get('ocr_line_id') == 'original')
    assert rejection['native_conflict']['handle'] == line.dxf.handle
    assert 'explicit transfer' in rejection['reason']
    assert adapter.document_digest(doc) == before


def native_text(doc, annotations, raw):
    row = annotations['lines'][0]
    entity = doc.modelspace().add_text(raw, dxfattribs={'insert': (80, 230), 'height': 15})
    attach(entity, dict(id='text/original', ocr_line_id=row['id'], raw=raw,
                        polygon_px=row['polygon_px'], binding=annotations['binding']))
    mask = adapter._polygon((301, 501), row['polygon_px'])
    return entity, mask


def test_bound_text_transfer_is_explicit_and_preserves_original_until_finalize():
    raw, annotations, doc = sheet()
    text, box = native_text(doc, annotations, '20')
    before = adapter.document_digest(doc)
    result = propose(raw, annotations, doc, annotation=box & (raw > 0))
    first = next(op for op in result['operations'] if op['ocr_line_ids'] == ['original'])
    assert first['text_transfer'] == [dict(handle=text.dxf.handle, ocr_line_id='original', literal='20',
        original_layer=text.dxf.layer, provenance_sha256=adapter.object_sha(provenance(text)))]
    assert not np.any(result['total_mask'] & box)
    assert adapter.document_digest(doc) == before


def test_published_text_consumed_id_can_transfer_but_dimension_owner_cannot():
    raw, annotations, doc = sheet()
    text, box = native_text(doc, annotations, '20')
    result = propose(raw, annotations, doc, annotation=box & (raw > 0), consumed_ocr_line_ids=['original'])
    first = next(op for op in result['operations'] if op['ocr_line_ids'] == ['original'])
    assert first['text_transfer'][0]['handle'] == text.dxf.handle
    assert result['coverage']['transferable_native_text_ids'] == ['original']
    baseline_dimension(raw, annotations, doc)
    repeated = propose(raw, annotations, doc, annotation=box & (raw > 0), consumed_ocr_line_ids=['original'])
    assert [op['ocr_line_ids'] for op in repeated['operations']] == [['second']]
    assert repeated['coverage']['transferable_native_text_ids'] == []


def test_unknown_consumed_id_remains_reserved_without_visible_text_proof():
    raw, annotations, doc = sheet()
    result = propose(raw, annotations, doc, consumed_ocr_line_ids=['original'])
    assert [op['ocr_line_ids'] for op in result['operations']] == [['second']]


def test_native_text_with_a_different_literal_cannot_be_hidden():
    raw, annotations, doc = sheet()
    text, box = native_text(doc, annotations, '70')
    result = propose(raw, annotations, doc, annotation=box & (raw > 0))
    assert [op['ocr_line_ids'] for op in result['operations']] == [['second']]
    assert text.dxf.text == '70'
    assert any('literal or source' in row['reason'] for row in result['rejections'])


def c12_ledger(raw, annotations, doc):
    entity, _ = baseline_dimension(raw, annotations, doc)
    relation = dict(id='paired-linear/original', head_ids=[h['id'] for h in annotations['heads'][:2]],
                    ocr_line_ids=['original'], source_pixel_sha256=annotations['binding']['source_pixel_sha256'])
    payload = dict(relation_id=relation['id'], source_pixel_sha256=relation['source_pixel_sha256'],
                   source_sha256='original-file', claims={}, archived=[], retained_native=[], text_handle='source-text')
    proof = dict(id='dimension-transfer/original', binding=annotations['binding'],
                 observed_texts=[dict(ocr_line_id='original', raw='20')],
                 source_relation_sha256=adapter.object_sha(relation),
                 source_transfer_ledger_sha256=adapter.object_sha(payload))
    # Replace the baseline metadata with the actual C12 schema: no head_ids and
    # no ocr_line_ids. The exact linked ledger is the ownership authority.
    entity.get_extension_dict()[APPID].clear()
    entity.get_extension_dict()[APPID].extend([(1, json.dumps(
        proof, ensure_ascii=True, sort_keys=True, separators=(',', ':')))])
    entity.set_xdata(APPID, [(1000, proof['id']), (1000, hashlib.sha256(json.dumps(
        proof, ensure_ascii=True, sort_keys=True, separators=(',', ':')).encode('ascii')).hexdigest())])
    ledger = dict(payload, dimension_handle=entity.dxf.handle, dimension_proof=proof)
    return dict(source_sha256=relation['source_pixel_sha256'], relations=[relation]), dict(
        source_pixel_sha256=relation['source_pixel_sha256'], ledger=[ledger])


def test_c12_heads_and_ocr_spatial_aliases_are_reserved_but_new_size_remains():
    raw, annotations, doc = sheet(third=True)
    relations, transfer = c12_ledger(raw, annotations, doc)
    for head in deepcopy(annotations['heads'][:2]):
        head['id'] = 'alias/'+head['id']
        annotations['heads'].append(head)
    annotations['lines'].append(dict(annotations['lines'][0], id='alias-original'))
    calls = []

    def recognize(crop):
        calls.append(crop.shape)
        return '20', .99

    result = propose(raw, annotations, doc, paired_relations=relations, paired_transfer=transfer, recognize=recognize)
    assert len(result['operations']) == 2
    assert {row['kind'] for row in result['operations']} == {'linear'}
    assert len(calls) == result['coverage']['actual_local_ocr_calls'] == 1
    assert all(not head.startswith('alias/') for row in result['operations'] for head in row['head_ids'])
    assert any(row['reason'] == 'head_already_owned_or_spatial_alias' for row in result['rejections'])


def test_cloned_output_keeps_original_ocr_path_binding_in_the_c12_ledger():
    raw, annotations, doc = sheet()
    nested = 'artifacts/unified/output/private/c12-baseline/attempts/base/output/'
    annotations['binding'].update(
        ocr=dict(path=nested+'page-001-ocr.json', sha256='c'*64),
        ocr_source=dict(path=nested+'page-001-processed.png', sha256='d'*64))
    relations, transfer = c12_ledger(raw, annotations, doc)

    # Copying the DXF is legitimate, but reconstructing load_inputs() against
    # the outer clone would change these exact source references. Equal file
    # digests alone must not silently authorize rebinding existing ownership.
    result = propose(raw, annotations, doc, paired_relations=relations, paired_transfer=transfer)
    assert len(result['operations']) == 1
    assert result['operations'][0]['ocr_line_ids'] == ['second']
    rebound = deepcopy(annotations)
    rebound['binding']['ocr']['path'] = 'artifacts/unified/output/page-001-ocr.json'
    rebound['binding']['ocr_source']['path'] = 'artifacts/unified/output/page-001-processed.png'
    with pytest.raises(ValueError, match='dimension, relation and ownership ledger disagree'):
        propose(raw, rebound, doc, paired_relations=relations, paired_transfer=transfer)


@pytest.mark.parametrize('damage', ['missing', 'relation', 'ledger', 'source', 'native-proof'])
def test_stale_c12_ownership_is_rejected(damage):
    raw, annotations, doc = sheet()
    relations, transfer = c12_ledger(raw, annotations, doc)
    if damage == 'missing':
        transfer = None
    elif damage == 'relation':
        relations['relations'][0]['head_ids'] = []
    elif damage == 'ledger':
        transfer['ledger'][0]['claims'] = {'foreign': [0, 100]}
    elif damage == 'source':
        transfer['source_pixel_sha256'] = 'bad'
    else:
        transfer['ledger'][0]['dimension_proof'] = dict(transfer['ledger'][0]['dimension_proof'], binding={})
    with pytest.raises(ValueError):
        propose(raw, annotations, doc, paired_relations=relations, paired_transfer=transfer)


def test_bad_partition_and_wrong_source_fail_before_recovery():
    raw, annotations, doc = sheet()
    annotations['binding']['source_pixel_sha256'] = 'different'
    with pytest.raises(ValueError, match='source-bound'):
        propose(raw, annotations, doc)
    annotations['binding']['source_pixel_sha256'] = adapter.array_sha(255-raw)
    source = raw > 0
    with pytest.raises(ValueError, match='partition'):
        adapter.propose(dict(gray=255-raw), annotations, doc, residual=source,
                        geometry_owned=source, annotation_owned=np.zeros_like(source))


def radial_sheet(kind):
    raw = np.zeros((230, 290), np.uint8)
    cv2.circle(raw, (100, 110), 40, 255, 1)
    if kind == 'radius':
        cv2.line(raw, (140, 110), (218, 110), 255, 1)
        rows = [(140, -1)]
        label = dict(id='radial', raw='R40', polygon_px=[[177, 80], [234, 80], [234, 103], [177, 103]])
        cv2.putText(raw, 'R40', (180, 99), cv2.FONT_HERSHEY_SIMPLEX, .6, 255, 1)
    else:
        cv2.line(raw, (60, 110), (140, 110), 255, 1)
        rows = [(60, 1), (140, -1)]
        label = dict(id='radial', raw='⌀80', polygon_px=[[177, 80], [234, 80], [234, 103], [177, 103]])
        cv2.putText(raw, '80', (194, 99), cv2.FONT_HERSHEY_SIMPLEX, .6, 255, 1)
        cv2.circle(raw, (185, 92), 5, 255, 1)
        cv2.line(raw, (180, 99), (190, 85), 255, 1)
    heads = []
    for x, direction in rows:
        polygon = [[x, 110], [x-direction*10, 106], [x-direction*10, 114]]
        cv2.fillConvexPoly(raw, np.asarray(polygon), 255)
        heads.append(dict(id=str(x), tip_px=[x, 110], direction=[direction, 0], polygon_px=polygon))
    doc = ezdxf.new('R2010', setup=True)
    doc.units = 0
    doc.modelspace().add_circle((100, len(raw)-1-110), 40)
    annotations = dict(heads=heads, lines=[label], binding=dict(source_pixel_sha256=adapter.array_sha(255-raw)))
    geometry = np.zeros_like(raw)
    cv2.circle(geometry, (100, 110), 40, 255, 1)
    raw = cv2.threshold(raw, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    annotations['binding']['source_pixel_sha256'] = adapter.array_sha(255-raw)
    return raw, annotations, doc, (geometry > 127) & (raw > 0)


@pytest.mark.parametrize('kind', ['radius', 'diameter'])
def test_radial_candidates_preserve_the_circle_anchor(kind):
    raw, annotations, doc, geometry = radial_sheet(kind)
    before = adapter.document_digest(doc)
    result = propose(raw, annotations, doc, geometry=geometry)
    assert len(result['proposals']) == 1, result['rejections']
    assert result['proposals'][0]['kind'] == kind
    assert not np.any(result['total_mask'] & geometry)
    assert adapter.document_digest(doc) == before


def test_a_recovered_dimension_reserves_its_heads_on_the_next_pass():
    raw, annotations, doc = sheet()
    first = propose(raw, annotations, doc)
    for proposal in first['proposals']:
        write_dimension(doc, proposal, len(raw), annotations['binding'])
    repeat = propose(raw, annotations, doc)
    assert not repeat['proposals'] and not repeat['total_mask'].any()


def test_unclassified_transverse_source_stroke_is_not_consumed():
    raw, annotations, doc = sheet()
    cv2.line(raw, (75, 35), (75, 125), 255, 1)
    annotations['binding']['source_pixel_sha256'] = adapter.array_sha(255-raw)
    result = propose(raw, annotations, doc)
    assert any(op['ocr_line_ids'] == ['original'] for op in result['operations'])
    assert not result['total_mask'][73:78, 75].any()
    assert raw[73:78, 75].all()


def test_angular_dimension_candidate_keeps_native_geometry_unchanged():
    raw = np.zeros((360, 370), np.uint8)
    cv2.ellipse(raw, (200, 200), (100, 100), 0, -90, 0, 255, 1)
    heads = []
    for identity, tip, direction in [('a', [300, 200], [0, 1]), ('b', [200, 100], [-1, 0])]:
        tip, direction = np.asarray(tip), np.asarray(direction)
        normal = np.array([-direction[1], direction[0]])
        polygon = np.asarray([tip, tip-12*direction-4*normal, tip-12*direction+4*normal])
        cv2.fillConvexPoly(raw, polygon, 255)
        heads.append(dict(id=identity, tip_px=tip.tolist(), direction=direction.tolist(), polygon_px=polygon.tolist()))
    cv2.putText(raw, '90', (271, 116), cv2.FONT_HERSHEY_SIMPLEX, .6, 255, 1)
    cv2.circle(raw, (300, 105), 2, 255, 1)
    raw = cv2.threshold(raw, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    annotations = dict(heads=heads, lines=[dict(id='angle', raw='90°',
        polygon_px=[[266, 96], [305, 96], [305, 119], [266, 119]])],
        binding=dict(source_pixel_sha256=adapter.array_sha(255-raw)))
    doc = ezdxf.new('R2010', setup=True)
    doc.units = 0
    result = propose(raw, annotations, doc)
    assert [row['kind'] for row in result['proposals']] == ['angular'], result['rejections']


def test_diagonal_diameter_shelf_is_an_explicit_supported_proposal():
    raw = np.zeros((190, 280), np.uint8)
    geometry = np.zeros_like(raw)
    cv2.circle(geometry, (100, 70), 50, 255, 1)
    raw |= geometry
    cv2.line(raw, (60, 40), (180, 130), 255, 1)
    cv2.line(raw, (180, 130), (236, 130), 255, 1)
    heads = []
    for identity, tip, direction in [('a', [60, 40], [.8, .6]), ('b', [140, 100], [-.8, -.6])]:
        tip, direction = np.asarray(tip, float), np.asarray(direction)
        normal = np.array([-direction[1], direction[0]])
        polygon = np.asarray([tip, tip-12*direction-4*normal, tip-12*direction+4*normal])
        cv2.fillConvexPoly(raw, np.rint(polygon).astype(np.int32), 255)
        heads.append(dict(id=identity, tip_px=tip.tolist(), direction=direction.tolist(), polygon_px=polygon.tolist()))
    cv2.putText(raw, '100', (195, 122), cv2.FONT_HERSHEY_SIMPLEX, .5, 255, 1)
    cv2.circle(raw, (189, 116), 4, 255, 1)
    cv2.line(raw, (185, 122), (193, 110), 255, 1)
    raw = cv2.threshold(raw, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    annotations = dict(heads=heads, lines=[dict(id='diameter', raw='⌀100',
        polygon_px=[[184, 100], [230, 100], [230, 130], [184, 130]])],
        binding=dict(source_pixel_sha256=adapter.array_sha(255-raw)))
    doc = ezdxf.new('R2010', setup=True)
    doc.units = 0
    doc.modelspace().add_circle((100, len(raw)-1-70), 50)
    result = propose(raw, annotations, doc, geometry=(geometry > 127) & (raw > 0))
    [proposal] = result['proposals']
    assert proposal['kind'] == 'diameter'
    assert proposal['shelf_length'] == pytest.approx(56)
    np.testing.assert_allclose(proposal['position'], [180, 130])
    assert len(proposal['paths']) == 3


def test_search_limits_are_reported_without_claiming_exhaustive_coverage():
    raw, annotations, doc = sheet()
    template = annotations['heads'][0]
    annotations['heads'] = [dict(template, id=str(i), direction=[0, 0]) for i in range(129)]
    result = propose(raw, annotations, doc)
    assert result['coverage']['head_prefix_limited']
    assert result['coverage']['processed_head_prefix'] == 128
    assert result['coverage']['actual_local_ocr_calls'] == 0
    assert not result['coverage']['exhaustive']
    raw, annotations, doc = sheet()
    template = annotations['lines'][0]
    annotations['lines'] = [dict(template, id=str(i), raw='x') for i in range(501)]
    result = propose(raw, annotations, doc)
    assert not result['proposals'] and result['coverage']['label_budget_exceeded']
    assert result['coverage']['available_label_count'] == 501
