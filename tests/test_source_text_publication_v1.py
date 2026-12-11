"""Integration behavior, negative ownership controls and exact CAD readback."""
from copy import deepcopy
import io

import ezdxf
import numpy as np
import pytest

from cad_recovery import source_text_publication_v1 as m
from cad_recovery.native_annotation_export_v1 import _text, APPID, provenance, snapshot
from cad_recovery.experimental_export_v1 import _solids
from cad_recovery.grid_role_revision_v1 import sha
from cad_recovery.text_publication_native_v1 import POLICY
from test_nested_source_text_claims_v1 import scene as source_scene


def scene():
    packet, annotations, owner, meta = source_scene()
    plan = m.compile_annotations(packet, annotations)
    doc = ezdxf.new('R2007', setup=True); doc.units = 0
    doc.appids.new(APPID); doc.styles.new('CAD_TEXT_DRAFT', dxfattribs={'font': 'cambria.ttc'})
    for name in ['TEXT_DRAFT', 'TEXT_REVIEW', 'TEXT_INK', 'UNRESOLVED_INK', 'ANNOTATION_SOURCE_REVIEW', 'SOURCE_INK']:
        doc.layers.new(name)
    for name in ['TEXT_REVIEW', 'ANNOTATION_SOURCE_REVIEW', 'SOURCE_INK']:
        doc.layers.get(name).off()
    binary = packet['gray'] == 0; archived = plan['replacement']
    _solids(doc.modelspace(), binary & ~archived, 40, 'TEXT_INK')
    _solids(doc.modelspace(), archived, 40, 'ANNOTATION_SOURCE_REVIEW')
    _solids(doc.modelspace(), binary, 40, 'SOURCE_INK')
    for row in plan['text']:
        _text(doc, row, 40, annotations['binding'])
    doc.modelspace().add_line((70, 0), (70, 39))
    stream = io.StringIO(); doc.write(stream); stream.seek(0); doc = ezdxf.read(stream)
    calls = []
    def reader(line, crop, working_sha):
        calls.append((line['id'], crop, working_sha))
        return dict(confirmed=True, native_source_integrity_validated=True, ocr_line_id=line['id'],
                    source_sha256='a'*64, working_source_sha256=working_sha, policy=deepcopy(POLICY),
                    raw=line['raw'], readings=[dict(raw=line['raw'])], reason='same_literal_original_reading')
    args = [packet, annotations, owner, meta, np.zeros_like(binary), 'a'*64, reader]
    return doc, args, calls


def test_nested_proposal_survives_complete_save_readback_without_double_glyph(tmp_path):
    doc, args, calls = scene(); baseline = tmp_path/'base.dxf'; target = tmp_path/'out.dxf'; doc.saveas(baseline)
    before_bytes = baseline.read_bytes()
    result = m.publish_file(baseline, target, *args)
    assert result['status'] == 'SOURCE_BOUND_TEXT_PUBLISHED' and result['glyph_pixels'] == 32
    assert result['native_queries'] == len(calls) == 1 and calls[0][1] == [8, 8, 39, 17]
    assert baseline.read_bytes() == before_bytes
    new = ezdxf.readfile(target)
    text = {provenance(e)['ocr_line_id']: e for e in new.modelspace().query('TEXT')}
    assert m.visible(new, text['long']) and not m.visible(new, text['fragment']) and m.visible(new, text['unrelated'])
    old = {provenance(e)['ocr_line_id']: e for e in doc.modelspace().query('TEXT')}
    assert snapshot(text['long']) == {**snapshot(old['long']), 'layer': 'TEXT_DRAFT'}
    assert not m.raster(new, args[0]['gray'].shape)[10:14, 10:12].any()
    assert m.raster(new, args[0]['gray'].shape, True)[10:14, 10:12].all()
    assert result['result']['source_partition_XOR'] == 0


@pytest.mark.parametrize('which', ['raw', 'source_sha256', 'working_source_sha256', 'ocr_line_id',
                                  'confirmed', 'native_source_integrity_validated', 'readings', 'policy', 'reason'])
def test_native_receipt_must_be_exact_and_does_not_retry(which):
    doc, args, calls = scene(); original = args[-1]
    wrong = {'raw': 'ABCD ', 'source_sha256': 'b'*64, 'working_source_sha256': 'b'*64, 'ocr_line_id': 'other',
             'confirmed': False, 'native_source_integrity_validated': False, 'readings': [], 'policy': {}, 'reason': 'other'}
    def reader(*a):
        result = original(*a); result[which] = wrong[which]; return result
    args[-1] = reader; before = m.document_sha(doc)
    mask, report = m.prepare(doc, *args)
    assert not mask.any() and not report['accepted'] and len(calls) == 1 and report['native_queries'] == 1
    assert m.document_sha(doc) == before


@pytest.mark.parametrize('kind', ['head', 'geometry', 'role', 'foreign_cad', 'foreign_polygon', 'decorated', 'wrong_layer'])
def test_unsafe_ownership_is_rejected_before_native_read(kind):
    doc, args, calls = scene(); packet, ann, owner, meta, protected = args[:5]
    if kind == 'head': protected[10, 10] = True
    elif kind == 'geometry': owner[10, 10] = 1; meta['objects'] = [dict(replaced_ink_pixels=1)]
    elif kind == 'role': packet['roles'][10, 10] = 1
    elif kind == 'foreign_cad': doc.modelspace().add_line((10, 26), (10, 32))
    elif kind == 'foreign_polygon':
        ann['lines'].append(dict(id='other', raw='other', polygon_px=[[9, 9], [12, 9], [12, 15], [9, 15]], confidence=.8))
    else:
        for e in doc.modelspace().query('SOLID'):
            if e.dxf.layer != 'TEXT_INK': continue
            if kind == 'decorated': e.new_extension_dict()
            else: e.dxf.layer = '0'
    before = m.document_sha(doc); mask, report = m.prepare(doc, *args)
    assert not mask.any() and not report['accepted'] and not calls and m.document_sha(doc) == before


@pytest.mark.parametrize('kind', ['CAD', 'mask', 'evidence'])
def test_precommit_staleness_rejected_without_erasure(kind):
    doc, args, calls = scene(); mask, report = m.prepare(doc, *args)
    if kind == 'CAD': doc.modelspace().add_line((79, 1), (79, 2))
    elif kind == 'mask': mask[0, 0] = True
    else: report['native_readings']['long']['raw'] = 'BAD'
    before = m.document_sha(doc)
    with pytest.raises(ValueError): m.apply(doc, mask, report)
    assert m.document_sha(doc) == before


def test_no_proposal_never_writes_or_replaces_existing_output(tmp_path):
    doc, args, calls = scene(); args[1]['lines'][1]['raw'] = 'unrelated'
    for e in doc.modelspace().query('TEXT'):
        if provenance(e)['ocr_line_id'] == 'fragment':
            proof = provenance(e); proof['raw'] = 'unrelated'; e.dxf.text = 'unrelated'; m.update_provenance(e, proof)
    source = tmp_path/'base.dxf'; target = tmp_path/'candidate.dxf'; doc.saveas(source)
    report = m.publish_file(source, target, *args)
    assert report['status'] == 'NO_GAIN' and not report['written'] and not target.exists() and not calls
    with pytest.raises(ValueError): m.publish_file(source, source, *args)
