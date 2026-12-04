"""Finite source-partition and transactional-publication checks for M3."""
from copy import deepcopy
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from PIL import Image
import pytest

from cad_recovery import unified_page_finalizer_v1 as final
from cad_recovery.dataset_layout_v1 import digest, encoded, read
from cad_recovery.experimental_export_v1 import _solids
from cad_recovery.grid_role_revision_v1 import sha
from cad_recovery.native_annotation_export_v1 import APPID, attach, provenance
from cad_recovery.native_dimension_recovery_v1 import write_dimension
from cad_recovery.part_admission_v1 import object_sha


def make_page(output, *, paired=False):
    output.mkdir()
    private = output/'private/page-001/native-cad-v5'
    private.mkdir(parents=True)
    gray = np.full((80, 120), 255, np.uint8)
    cv2.line(gray, (10, 40), (90, 40), 0, 1)
    cv2.fillPoly(gray, [np.array([[10, 40], [16, 37], [16, 43]]),
                        np.array([[90, 40], [84, 37], [84, 43]])], 0)
    gray[5:11, 48:58] = 0
    gray[65, 20:40] = 0
    ink = gray == 0
    geometry = np.zeros_like(ink)
    geometry[65, 20:40] = True
    annotation = np.zeros_like(ink)
    annotation[5:11, 48:58] = True
    residual = ink & ~(geometry | annotation)
    baseline = dict(geometry=geometry.copy(), annotation=annotation.copy(), residual=residual.copy())
    for name, mask in (('geometry-base-removed', geometry), ('annotated-replaced', annotation),
                       ('annotated-residual', residual), ('geometry-base-ownership', geometry)):
        Image.fromarray(mask.astype(np.uint8)*(1 if name.endswith('ownership') else 255)).save(private/(name+'.png'))
    binding = dict(source_pixel_sha256=sha(gray), ocr={'sha256':'a'*64})
    doc = ezdxf.new('R2010', setup=True)
    doc.units = 0
    doc.appids.new(APPID)
    for name in ('SOURCE_INK', 'ANNOTATION_SOURCE_REVIEW', 'TEXT_REVIEW', 'TEXT_DRAFT',
                 'DIMENSIONS_DRAFT', 'UNRESOLVED_INK', 'GEOMETRY_DRAFT', 'DIMENSION_TRANSFER_SOURCE'):
        doc.layers.new(name)
    for name in ('SOURCE_INK', 'ANNOTATION_SOURCE_REVIEW', 'TEXT_REVIEW', 'DIMENSION_TRANSFER_SOURCE'):
        doc.layers.get(name).off()
    geom = doc.modelspace().add_line((20, 14), (39, 14), dxfattribs={'layer':'GEOMETRY_DRAFT'})
    label = dict(id='label-20', text='80', height=6,
                 polygon=np.array([[48., 5], [58, 5], [58, 11], [48, 11]]))
    proposal = dict(kind='linear', label=label, text='80', angle=0,
                    anchors=[np.array([10., 40]), np.array([90., 40])], position=np.array([50., 40]),
                    paths=[np.array([[10., 40], [90, 40]])],
                    heads=[dict(id='left', length=6., tip=np.array([10., 40]),
                                polygon=np.array([[10., 40], [16, 37], [16, 43]])),
                           dict(id='right', length=6., tip=np.array([90., 40]),
                                polygon=np.array([[90., 40], [84, 37], [84, 43]]))])
    text = doc.modelspace().add_text('80', dxfattribs={'insert':(48, 68), 'height':6, 'layer':'TEXT_DRAFT'})
    text_proof = dict(id='ocr-text/label-20', ocr_line_id=label['id'], raw='80', binding=binding,
                      polygon_px=label['polygon'].tolist(), visible=True)
    attach(text, text_proof)
    records = [dict(text_proof, handle=text.dxf.handle, type='TEXT')]
    artifacts = dict(dxf='page-001.dxf', dxf_preview='page-001-dxf.png', native_annotations='page-001-native-annotations.json',
                     demo_export='page-001-demo-export.json', source_binding_guard='page-001-source-binding-guard.json')
    if paired:
        work = output/'private/page-001/paired-dimensions'
        work.mkdir()
        taken_residual = np.zeros_like(ink)
        taken_residual[40, 35:45] = True
        taken_native = geometry.copy()
        geometry &= ~taken_native
        residual &= ~taken_residual
        annotation |= taken_native | taken_residual
        geom.dxf.layer = 'DIMENSION_TRANSFER_SOURCE'
        other = deepcopy(proposal)
        other['label']['id'] = 'paired-label'
        records.append(write_dimension(doc, other, gray.shape[0], binding))
        for name, mask in (('transferred-native', taken_native), ('consumed-residual', taken_residual)):
            Image.fromarray(mask.astype(np.uint8)*255).save(work/(name+'.png'))
        (work/'relations.json').write_bytes(encoded(dict(relations=[])))
        artifacts['paired_dimensions'] = 'page-001-paired-dimensions.json'
    _solids(doc.modelspace(), residual, gray.shape[0], 'UNRESOLVED_INK')
    _solids(doc.modelspace(), annotation, gray.shape[0], 'ANNOTATION_SOURCE_REVIEW')
    _solids(doc.modelspace(), ink, gray.shape[0], 'SOURCE_INK')
    doc.saveas(output/artifacts['dxf'])
    Image.new('RGB', (120, 80), 'white').save(output/artifacts['dxf_preview'])
    actual = final.counts(ezdxf.readfile(output/artifacts['dxf']))
    partition = final._check_partition(ink, geometry, annotation, residual)
    ann = dict(source_pixel_sha256=sha(gray), **partition, counts=actual['modelspace_counts'],
               annotations=records, binding=binding, consumed_ocr_line_ids=[], source_partition_exact=True,
               native_text_count=1, native_mtext_count=0, visible_text_count=1,
               native_dimension_count=int(paired), native_leader_count=0,
               geometry={'object_count':int(not paired), 'kind_counts':{'line':int(not paired)}},
               dxf_sha256=digest(output/artifacts['dxf']))
    summary = dict(**actual, **partition, dxf_sha256=ann['dxf_sha256'], preview_sha256=digest(output/artifacts['dxf_preview']))
    (output/artifacts['native_annotations']).write_bytes(encoded(ann))
    (output/artifacts['demo_export']).write_bytes(encoded(summary))
    (output/artifacts['source_binding_guard']).write_bytes(encoded({'withheld':[]}))
    page = dict(page_index=0, status='completed', artifacts=artifacts, demo_export=summary)
    (output/'page-001-report.json').write_bytes(encoded(page))
    if paired:
        report = dict(native_mask_sha256=sha(taken_native), residual_mask_sha256=sha(taken_residual),
                      transferred_native_pixels=int(taken_native.sum()), consumed_residual_pixels=int(taken_residual.sum()),
                      source_pixel_sha256=sha(gray), dxf_sha256=ann['dxf_sha256'],
                      ledger=[dict(native_source_pixels=int(taken_native.sum()), residual_source_pixels=int(taken_residual.sum()))])
        (output/artifacts['paired_dimensions']).write_bytes(encoded(report))
    return page, dict(gray=gray), dict(binding=binding), proposal, text.dxf.handle, baseline


def make_result(state, annotations, proposal, handle, *, accepted=True):
    from cad_recovery.unified_annotation_candidates_v1 import document_digest, proposal_digest
    claim = state['residual'].copy() if accepted else np.zeros_like(state['residual'])
    proof = provenance(state['doc'].entitydb[handle])
    operation = dict(id='dimension/one', proposal_index=0, proposal_sha256=proposal_digest(proposal),
                     kind='linear', head_ids=['left', 'right'], ocr_line_ids=['label-20'],
                     residual_claim_sha256=sha(claim), residual_pixels=int(claim.sum()),
                     protected_shared_pixels=0, text_transfer=[dict(handle=handle, ocr_line_id='label-20', literal='80',
                     original_layer='TEXT_DRAFT', provenance_sha256=object_sha(proof))])
    return dict(binding=annotations['binding'], baseline_doc_sha256=document_digest(state['doc']),
                source_pixel_sha256=annotations['binding']['source_pixel_sha256'],
                mask_sha256={k:sha(state[k]) for k in ('residual', 'geometry_owned', 'annotation_owned')},
                operations=[operation] if accepted else [], proposals=[proposal] if accepted else [],
                masks=[claim] if accepted else [], total_mask=claim, rejections=[])


def public_bytes(output):
    return {p.relative_to(output).as_posix():p.read_bytes() for p in output.rglob('*')
            if p.is_file() and 'unified-finalization' not in p.parts}


@pytest.mark.parametrize('paired', [False, True])
def test_finalization_preserves_ink_and_existing_native_and_derives_actual_counts(tmp_path, paired):
    output = tmp_path/'page'
    page, packet, annotations, proposal, text, baseline = make_page(output, paired=paired)
    state = final.load_c12_partition(output, page, packet['gray'])
    native = {e.dxf.handle:final._tags(e) for e in state['doc'].modelspace().query('LINE DIMENSION')}
    original_masks = {p.name:p.read_bytes() for p in (output/'private/page-001/native-cad-v5').glob('*.png')}
    result = make_result(state, annotations, proposal, text)
    proof = final.finalize_page(output, page, packet, annotations, result, {'sha256':'b'*64})
    doc = ezdxf.readfile(output/page['artifacts']['dxf'])
    assert all(final._tags(doc.entitydb[handle]) == tags for handle, tags in native.items())
    assert doc.entitydb[text].dxf.layer == 'TEXT_REVIEW'
    assert len(doc.modelspace().query('DIMENSION')) == 1+int(paired)
    assert page['demo_export']['automatic_dimensions'] == 1+int(paired)
    assert page['demo_export']['visible_text_count'] == 0
    assert page['demo_export']['residual_pixels'] == 0
    assert sum(proof['partition'][key] for key in ('geometry_replaced_pixels', 'annotation_replaced_pixels', 'residual_pixels')) == proof['partition']['source_pixels']
    assert proof['partition']['geometry_replaced_pixels'] == (0 if paired else int(baseline['geometry'].sum()))
    assert proof['partition']['annotation_replaced_pixels'] == int(state['annotation_owned'].sum()+state['residual'].sum())
    assert page['demo_export']['dxf_sha256'] == digest(output/page['artifacts']['dxf'])
    assert page['demo_export']['preview_sha256'] == digest(output/page['artifacts']['dxf_preview'])
    assert final.counts(doc)['modelspace_counts'] == read(output/page['artifacts']['native_annotations'])['counts']
    assert final.counts(doc)['visible_modelspace_counts'] == page['demo_export']['visible_modelspace_counts']
    assert read(output/'page-001-report.json') == page
    assert original_masks == {p.name:p.read_bytes() for p in (output/'private/page-001/native-cad-v5').glob('*.png')}
    before = public_bytes(output)
    with pytest.raises(FileExistsError):
        final.finalize_page(output, page, packet, annotations, result, {'sha256':'b'*64})
    assert before == public_bytes(output)


def test_rejected_candidates_leave_dxf_preview_and_partition_exact(tmp_path):
    output = tmp_path/'page'
    page, packet, annotations, proposal, text, _ = make_page(output)
    state = final.load_c12_partition(output, page, packet['gray'])
    dxf, preview = (output/page['artifacts']['dxf']).read_bytes(), (output/page['artifacts']['dxf_preview']).read_bytes()
    result = make_result(state, annotations, proposal, text, accepted=False)
    result['rejections'] = [dict(reason='shared_head_occupied')]
    proof = final.finalize_page(output, page, packet, annotations, result, {'sha256':'b'*64}, render=False)
    assert (output/page['artifacts']['dxf']).read_bytes() == dxf
    assert (output/page['artifacts']['dxf_preview']).read_bytes() == preview
    assert proof['new_dimensions'] == 0
    assert proof['partition'] == {key:state['annotation_report'][key] for key in proof['partition']}


@pytest.mark.parametrize('fault', ['doc', 'source', 'partition', 'proposal', 'claim', 'text', 'total'])
def test_stale_or_conflicting_input_never_changes_page(tmp_path, fault):
    output = tmp_path/'page'
    page, packet, annotations, proposal, text, _ = make_page(output)
    state = final.load_c12_partition(output, page, packet['gray'])
    result = make_result(state, annotations, proposal, text)
    if fault == 'doc': result['baseline_doc_sha256'] = 'wrong'
    elif fault == 'source': result['source_pixel_sha256'] = 'wrong'
    elif fault == 'partition': result['mask_sha256']['residual'] = 'wrong'
    elif fault == 'proposal': result['proposals'][0]['text'] = '999'
    elif fault == 'text': result['operations'][0]['text_transfer'][0]['literal'] = '999'
    elif fault == 'total': result['total_mask'] = np.zeros_like(state['residual'])
    elif fault == 'claim':
        result['masks'][0] = state['residual'] | state['geometry_owned']
        result['total_mask'] = result['masks'][0].copy()
        result['operations'][0].update(residual_claim_sha256=sha(result['masks'][0]), residual_pixels=int(result['masks'][0].sum()))
    before, old_page = public_bytes(output), deepcopy(page)
    with pytest.raises(ValueError):
        final.finalize_page(output, page, packet, annotations, result, {'sha256':'b'*64})
    assert public_bytes(output) == before and page == old_page


def test_publication_failure_restores_exact_previous_page(tmp_path, monkeypatch):
    output = tmp_path/'page'
    page, packet, annotations, proposal, text, _ = make_page(output)
    state = final.load_c12_partition(output, page, packet['gray'])
    result = make_result(state, annotations, proposal, text)
    before, old_page = public_bytes(output), deepcopy(page)
    replace = final.os.replace
    calls = []
    def failing_replace(source, target):
        calls.append(str(target))
        if len(calls) == 3:
            raise OSError('injected publication failure')
        return replace(source, target)
    monkeypatch.setattr(final.os, 'replace', failing_replace)
    with pytest.raises(OSError, match='injected'):
        final.finalize_page(output, page, packet, annotations, result, {'sha256':'b'*64})
    assert public_bytes(output) == before and page == old_page


def test_c12_paired_masks_cannot_disagree_with_current_report(tmp_path):
    output = tmp_path/'page'
    page, packet, _, _, _, _ = make_page(output, paired=True)
    file = output/page['artifacts']['native_annotations']
    report = read(file)
    report['geometry_replaced_pixels'] += 1
    file.write_bytes(encoded(report))
    with pytest.raises(ValueError, match='annotation counts'):
        final.load_c12_partition(output, page, packet['gray'])


def make_observed_page(output):
    """Use the real arrow/OCR observations from the adapter's regression sheet."""
    from test_unified_annotation_candidates_v1 import sheet
    page, _, _, _, _, _ = make_page(output)
    raw, annotations, doc = sheet()
    packet = dict(gray=255-raw)
    ink, empty = raw > 0, np.zeros_like(raw, dtype=bool)
    for name in ('SOURCE_INK', 'ANNOTATION_SOURCE_REVIEW', 'TEXT_REVIEW', 'TEXT_DRAFT', 'UNRESOLVED_INK'):
        doc.layers.new(name)
    for name in ('SOURCE_INK', 'ANNOTATION_SOURCE_REVIEW', 'TEXT_REVIEW'):
        doc.layers.get(name).off()
    _solids(doc.modelspace(), ink, len(raw), 'SOURCE_INK')
    _solids(doc.modelspace(), ink, len(raw), 'UNRESOLVED_INK')
    doc.saveas(output/page['artifacts']['dxf'])
    private = output/'private/page-001/native-cad-v5'
    for name, mask in (('geometry-base-removed', empty), ('annotated-replaced', empty),
                       ('annotated-residual', ink), ('geometry-base-ownership', empty)):
        Image.fromarray(mask.astype(np.uint8)*255).save(private/(name+'.png'))
    current = read(output/page['artifacts']['native_annotations'])
    actual = final.counts(ezdxf.readfile(output/page['artifacts']['dxf']))
    partition = final._check_partition(ink, empty, empty, ink)
    current.update(**partition, source_pixel_sha256=sha(packet['gray']), binding=annotations['binding'],
                   annotations=[], native_text_count=0, visible_text_count=0, counts=actual['modelspace_counts'],
                   geometry={'object_count':0, 'kind_counts':{}}, dxf_sha256=digest(output/page['artifacts']['dxf']))
    (output/page['artifacts']['native_annotations']).write_bytes(encoded(current))
    page['demo_export'].update(**actual, **partition, dxf_sha256=current['dxf_sha256'])
    (output/page['artifacts']['demo_export']).write_bytes(encoded(page['demo_export']))
    (output/'page-001-report.json').write_bytes(encoded(page))
    return page, packet, annotations


def test_real_readonly_producer_to_final_dxf(tmp_path):
    from cad_recovery import unified_annotation_candidates_v1 as adapter
    output = tmp_path/'page'
    page, packet, annotations = make_observed_page(output)
    state = final.load_c12_partition(output, page, packet['gray'])
    result = adapter.propose(packet, annotations, state['doc'], residual=state['residual'],
                             geometry_owned=state['geometry_owned'], annotation_owned=state['annotation_owned'])
    assert len(result['operations']) == 2
    proof = final.finalize_page(output, page, packet, annotations, result, {'sha256':'b'*64})
    doc = ezdxf.readfile(output/page['artifacts']['dxf'])
    assert len(doc.modelspace().query('DIMENSION')) == proof['new_dimensions'] == 2
    assert proof['proposal_coverage']['generated_candidates'] == 2
    assert page['demo_export']['automatic_dimensions'] == 2
    assert np.array_equal(final._solid_mask(doc, packet['gray'].shape, source=True), packet['gray'] == 0)
    assert sum(proof['partition'][key] for key in ('geometry_replaced_pixels', 'annotation_replaced_pixels', 'residual_pixels')) == proof['partition']['source_pixels']


def test_dimensions_and_arc_join_share_one_finalization_without_new_ink_claim(tmp_path):
    from cad_recovery import unified_annotation_candidates_v1 as adapter
    from cad_recovery import unified_arc_candidates_v1 as arcs
    from cad_recovery.cad_object_export_v2 import APPID as OBJECT_APPID, _provenance
    output = tmp_path/'page'
    page, packet, annotations = make_observed_page(output)
    doc = ezdxf.readfile(output/page['artifacts']['dxf'])
    for solid in list(doc.modelspace().query('SOLID')):
        doc.modelspace().delete_entity(solid)
    doc.layers.new('PART_CV')
    doc.appids.new(OBJECT_APPID)
    geometry = np.zeros_like(packet['gray'], dtype=np.uint8)
    owners = np.zeros_like(packet['gray'], dtype=np.uint8)
    raw = 255-packet['gray']
    def trace(begin, end):
        angles = np.radians(np.linspace(begin, end, 150))
        return np.rint(np.column_stack((220+25*np.cos(angles), 120-25*np.sin(angles)))).astype(np.int32)
    cv2.polylines(raw, [trace(0, 110)], False, 255, 1)
    for label, (start, end) in enumerate(((0, 50), (52, 110)), 1):
        cv2.polylines(geometry, [trace(start, end)], False, 255, 1)
        cv2.polylines(owners, [trace(start, end)], False, label, 1)
    cv2.circle(raw, (400, 90), 12, 255, 1)
    cv2.circle(geometry, (400, 90), 12, 255, 1)
    cv2.circle(owners, (400, 90), 12, 3, 1)
    packet['gray'] = 255-raw
    annotations['binding']['source_pixel_sha256'] = sha(packet['gray'])
    old_arcs = []
    for label, (start, end) in enumerate(((0, 50), (52, 110)), 1):
        arc = doc.modelspace().add_arc((220, len(raw)-1-120), 25, start, end, dxfattribs={'layer':'PART_CV'})
        _provenance(arc, dict(id='test-arc/'+str(label), kind='arc', role=1, path_ids=['path/'+str(label)],
                    source_members=[dict(candidate_id='candidate/'+str(label), path_id='path/'+str(label),
                    source_observation_id='source/'+str(label), source_index_interval=[0, 50])]), sha(packet['gray']))
        old_arcs.append(arc.dxf.handle)
    circle = doc.modelspace().add_circle((400, len(raw)-1-90), 12, dxfattribs={'layer':'PART_CV'})
    circle_tags = final._tags(circle)
    residual = (raw > 0) & ~(geometry > 0)
    _solids(doc.modelspace(), raw > 0, len(raw), 'SOURCE_INK')
    _solids(doc.modelspace(), residual, len(raw), 'UNRESOLVED_INK')
    doc.saveas(output/page['artifacts']['dxf'])
    private = output/'private/page-001/native-cad-v5'
    Image.fromarray(geometry).save(private/'geometry-base-removed.png')
    Image.fromarray(owners).save(private/'geometry-base-ownership.png')
    Image.fromarray(residual.astype(np.uint8)*255).save(private/'annotated-residual.png')
    ann_path = output/page['artifacts']['native_annotations']
    ann = read(ann_path)
    actual = final.counts(ezdxf.readfile(output/page['artifacts']['dxf']))
    partition = final._check_partition(raw > 0, geometry > 0, np.zeros_like(residual), residual)
    ann.update(**partition, source_pixel_sha256=sha(packet['gray']), binding=annotations['binding'],
               counts=actual['modelspace_counts'], dxf_sha256=digest(output/page['artifacts']['dxf']))
    ann_path.write_bytes(encoded(ann))
    page['demo_export'].update(**actual, **partition, dxf_sha256=ann['dxf_sha256'])
    (output/page['artifacts']['demo_export']).write_bytes(encoded(page['demo_export']))
    (output/'page-001-report.json').write_bytes(encoded(page))
    state = final.load_c12_partition(output, page, packet['gray'])
    dimensions = adapter.propose(packet, annotations, state['doc'], residual=state['residual'],
                                 geometry_owned=state['geometry_owned'], annotation_owned=state['annotation_owned'])
    arc_result = arcs.propose(packet, annotations, state['doc'])
    assert len(dimensions['operations']) == 2 and len(arc_result['operations']) == 1
    proof = final.finalize_page(output, page, packet, annotations, dimensions, {'sha256':'b'*64}, arc_repairs=arc_result)
    final_doc = ezdxf.readfile(output/page['artifacts']['dxf'])
    assert final._tags(final_doc.entitydb[circle.dxf.handle]) == circle_tags
    assert all(not final.visible(final_doc, final_doc.entitydb[handle]) for handle in old_arcs)
    assert page['demo_export']['visible_modelspace_counts']['ARC'] == 1
    assert page['demo_export']['visible_modelspace_counts']['CIRCLE'] == 1
    assert page['demo_export']['automatic_dimensions'] == 2
    assert proof['arc_repairs']['new_owned_pixels'] == 0
    assert proof['partition']['geometry_replaced_pixels'] == int((geometry > 0).sum())
    assert proof['partition']['annotation_replaced_pixels'] == int(dimensions['total_mask'].sum())
    assert sum(proof['partition'][key] for key in ('geometry_replaced_pixels', 'annotation_replaced_pixels', 'residual_pixels')) == proof['partition']['source_pixels']


def test_real_producer_transfers_previously_consumed_visible_text(tmp_path):
    from cad_recovery import unified_annotation_candidates_v1 as adapter
    from test_unified_annotation_candidates_v1 import native_text
    output = tmp_path/'page'
    page, packet, annotations = make_observed_page(output)
    doc = ezdxf.readfile(output/page['artifacts']['dxf'])
    text, box = native_text(doc, annotations, '20')
    glyph = box & (packet['gray'] == 0)
    residual = (packet['gray'] == 0) & ~glyph
    for solid in list(doc.modelspace().query('SOLID')):
        if final.visible(doc, solid):
            doc.modelspace().delete_entity(solid)
    _solids(doc.modelspace(), residual, len(glyph), 'UNRESOLVED_INK')
    _solids(doc.modelspace(), glyph, len(glyph), 'ANNOTATION_SOURCE_REVIEW')
    doc.saveas(output/page['artifacts']['dxf'])
    private = output/'private/page-001/native-cad-v5'
    Image.fromarray(glyph.astype(np.uint8)*255).save(private/'annotated-replaced.png')
    Image.fromarray(residual.astype(np.uint8)*255).save(private/'annotated-residual.png')
    ann_path = output/page['artifacts']['native_annotations']
    ann = read(ann_path)
    actual = final.counts(ezdxf.readfile(output/page['artifacts']['dxf']))
    partition = final._check_partition(packet['gray'] == 0, np.zeros_like(glyph), glyph, residual)
    ann.update(**partition, annotations=[dict(provenance(text), handle=text.dxf.handle, type='TEXT', visible=True)],
               consumed_ocr_line_ids=['original'], native_text_count=1, visible_text_count=1,
               counts=actual['modelspace_counts'], dxf_sha256=digest(output/page['artifacts']['dxf']))
    ann_path.write_bytes(encoded(ann))
    page['demo_export'].update(**actual, **partition, dxf_sha256=ann['dxf_sha256'])
    (output/page['artifacts']['demo_export']).write_bytes(encoded(page['demo_export']))
    (output/'page-001-report.json').write_bytes(encoded(page))
    state = final.load_c12_partition(output, page, packet['gray'])
    result = adapter.propose(packet, annotations, state['doc'], residual=state['residual'],
                             geometry_owned=state['geometry_owned'], annotation_owned=state['annotation_owned'],
                             consumed_ocr_line_ids=state['annotation_report']['consumed_ocr_line_ids'])
    assert len(result['operations']) == 2
    first = next(op for op in result['operations'] if op['ocr_line_ids'] == ['original'])
    assert first['text_transfer'][0]['handle'] == text.dxf.handle
    proof = final.finalize_page(output, page, packet, annotations, result, {'sha256':'b'*64})
    doc = ezdxf.readfile(output/page['artifacts']['dxf'])
    assert doc.entitydb[text.dxf.handle].dxf.text == '20'
    assert doc.entitydb[text.dxf.handle].dxf.layer == 'TEXT_REVIEW'
    assert page['demo_export']['automatic_dimensions'] == 2 and page['demo_export']['visible_text_count'] == 0
    assert proof['partition']['annotation_replaced_pixels'] == int(glyph.sum()+result['total_mask'].sum())


def test_read_generated_creation_time_does_not_invalidate_real_finalization(tmp_path, monkeypatch):
    from datetime import datetime
    from cad_recovery.unified_annotation_candidates_v1 import document_digest
    import ezdxf.document
    output = tmp_path/'page'
    page, packet, annotations, proposal, text, _ = make_page(output, paired=True)
    raw_sha = digest(output/page['artifacts']['dxf'])
    class FirstClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 4, 12, 0, 0, tzinfo=tz)
    class NextClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 5, 12, 0, 0, tzinfo=tz)
    monkeypatch.setattr(ezdxf.document, 'datetime', FirstClock)
    first = final.load_c12_partition(output, page, packet['gray'])
    result = make_result(first, annotations, proposal, text)
    monkeypatch.setattr(ezdxf.document, 'datetime', NextClock)
    second = final.load_c12_partition(output, page, packet['gray'])
    assert first['doc'].header['$TDCREATE'] != second['doc'].header['$TDCREATE']
    assert first['baseline_dxf_sha256'] == second['baseline_dxf_sha256'] == raw_sha
    assert document_digest(first['doc']) == document_digest(second['doc'])
    second['doc'].header['$TDUPDATE'] += 1
    assert document_digest(first['doc']) != document_digest(second['doc'])
    proof = final.finalize_page(output, page, packet, annotations, result, {'sha256':'b'*64})
    assert proof['new_dimensions'] == 1 and proof['baseline_dxf_sha256'] == raw_sha
