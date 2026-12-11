"""Publish existing source-bound TEXT after one independent native rereading.

Two proposal mechanisms are allowed: exact digital margin rulings and unique
nested OCR claims. Neither names, expected readings nor evaluation coordinates
enter this module. The input is the actual un-compacted C12 source/CAD packet.
Only whole, unowned residual glyphs are replaced; every other CAD tag survives.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import math

import cv2
import ezdxf
import numpy as np
from ezdxf import bbox
from ezdxf.lldxf.tagwriter import TagCollector

from .digital_text_ruling_v1 import compile_annotations as ruling_plan
from .digital_text_ruling_v1 import Budget
from .quantized_text_boundary_v1 import boundary_margin
from .nested_source_text_claims_v1 import analyze, context_sha, projection
from .native_annotation_plan_v1 import compile_annotations, polygon_mask
from .native_annotation_export_v1 import APPID, provenance, snapshot
from .residual_text_publication_v1 import solid_rectangle, shape_veto, update_provenance
from .text_publication_native_v1 import POLICY as NATIVE_POLICY
from .experimental_export_v1 import _solids
from .demo_export_v1 import merged_runs
from .grid_role_revision_v1 import sha
from .part_admission_v1 import object_sha

SCHEMA = 'source-text-publication/1.0'
SOURCE_LAYERS = {'TEXT_INK', 'UNRESOLVED_INK'}
MAXIMUM_PIXELS = 4_000_000
MAXIMUM_TEXTS = 256
MAXIMUM_ENTITIES = 100_000


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def visible(doc, entity):
    layer = doc.layers.get(entity.dxf.layer)
    return not (layer.is_off() or layer.is_frozen() or entity.dxf.get('invisible', 0))


def tags(entity):
    return [(t.code, str(t.value)) for t in TagCollector.dxftags(entity)]


def document_sha(doc):
    return object_sha({h: tags(e) for h, e in doc.entitydb.items() if e.is_alive})


def raster(doc, shape, archive=False):
    result = np.zeros(shape, bool)
    for entity in doc.modelspace().query('SOLID'):
        if archive:
            if entity.dxf.layer != 'ANNOTATION_SOURCE_REVIEW':
                continue
            need(not visible(doc, entity), 'Source archive must remain hidden')
        elif not visible(doc, entity):
            continue
        l, t, r, b = solid_rectangle(entity, shape)
        need(not result[t:b, l:r].any(), 'Overlapping actual source rectangles')
        result[t:b, l:r] = True
    return result


def proposals(packet, annotations, ownership, metadata, *, cancelled=lambda: False):
    """Return deterministic proposals, preserving every original observation."""
    need(packet['gray'].size <= MAXIMUM_PIXELS, 'Bounded source frame required')
    need(len(annotations['lines']) <= MAXIMUM_TEXTS, 'OCR observation budget')
    before = compile_annotations(packet, annotations)
    after = ruling_plan(packet, annotations)
    nested = analyze(packet, annotations, ownership, metadata,
                     expected_context_sha256=context_sha(packet, annotations, ownership, metadata),
                     cancelled=cancelled)
    old = {r['line']['id']: r for r in before['text']}
    new = {r['line']['id']: r for r in after['text']}
    decisions = {r['ocr_line_id']: r for r in after['publication_proof']['decisions']}
    candidates = []
    for identity in sorted(old):
        if old[identity]['visible'] or not new[identity]['visible']:
            continue
        candidates.append(dict(ocr_line_id=identity, mechanism='digital_margin_ruling',
                               exempt_fragment_ids=[], evidence=decisions[identity]))
    for group in nested['groups']:
        if group['parent_id'] in nested['qualified_parent_ids']:
            candidates.append(dict(ocr_line_id=group['parent_id'], mechanism='nested_source_claim',
                                   exempt_fragment_ids=group['fragment_ids'], evidence=group))
    # Independent boundary-only evidence; the old digital margin predicate and
    # every whole-glyph ownership guard remain unchanged.
    selected = {r['ocr_line_id'] for r in candidates}
    claims = Counter(c for r in before['text'] for c in r['full_components'])
    _, raw = cv2.threshold(packet['gray'], 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, component_stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    boundary_budget = Budget(cancelled=cancelled)
    for identity in sorted(old):
        row = old[identity]
        if (identity in selected or row['visible'] or row['conflict'] or row['orientation_uncertain']
                or row['consumed_by_dimension'] or not row['full_components'] or not row['partial_components']
                or not all(claims[c] == 1 for c in row['full_components'])):
            continue
        proofs = []
        for component in row['partial_components']:
            evidence = boundary_margin(labels, component, row['line']['polygon_px'], boundary_budget)
            if evidence is None:
                break
            pixels = int(component_stats[component, cv2.CC_STAT_AREA])
            evidence.update(source_component_pixels=pixels,
                            raster_contact_source_fraction=evidence['raster_contact_pixels']/pixels,
                            continuous_contact_source_fraction=evidence['total_contact_cell_area_px']/pixels)
            proofs.append(evidence)
        else:
            candidates.append(dict(ocr_line_id=identity, mechanism='quantized_polygon_boundary_ruling',
                                   exempt_fragment_ids=[], evidence=dict(rulings=proofs)))
    ids = [r['ocr_line_id'] for r in candidates]
    need(len(ids) == len(set(ids)), 'Two proposal mechanisms claim one observation')
    return dict(schema=SCHEMA, input_context_sha256=context_sha(packet, annotations, ownership, metadata),
                before_plan=projection(before), candidates=candidates,
                digital_proof=after['publication_proof'], nested_proof=nested,
                boundary_source_budget=boundary_budget.stats(),
                source_bank=deepcopy(annotations['lines']))


def _native_confirmed(evidence, line, source_sha, working_sha):
    return (evidence.get('confirmed') is True
            and evidence.get('native_source_integrity_validated') is True
            and evidence.get('ocr_line_id') == line['id']
            and evidence.get('source_sha256') == source_sha
            and evidence.get('working_source_sha256') == working_sha
            and evidence.get('policy') == NATIVE_POLICY
            and evidence.get('reason') == 'same_literal_original_reading'
            and evidence.get('raw') == line['raw']
            and len(evidence.get('readings', [])) == 1
            and evidence['readings'][0].get('raw') == line['raw'])


def prepare(doc, packet, annotations, ownership, metadata, protected, source_sha,
            native_rereader, *, cancelled=lambda: False):
    """Read-only qualification; at most one source query per proposed line.

    A refusal affects that independent candidate, never causes a retry, changed
    threshold or different crop. Invalid packet bindings abort the whole pass.
    """
    shape = packet['gray'].shape
    need(len(doc.modelspace()) <= MAXIMUM_ENTITIES and doc.units == 0, 'Bounded unitless source CAD required')
    need(protected.dtype == bool and protected.shape == shape, 'Exact head protection required')
    certificate = proposals(packet, annotations, ownership, metadata, cancelled=cancelled)
    before = {r['id']: r for r in certificate['before_plan']}
    lines = {r['id']: r for r in annotations['lines']}
    working_sha = sha(packet['gray'])
    by_id = {}
    for entity in doc.modelspace().query('TEXT MTEXT'):
        if not entity.has_xdata(APPID):
            continue
        proof = provenance(entity)
        identity = proof.get('ocr_line_id')
        if identity is None:
            continue
        need(identity not in by_id and identity in lines, 'Unique current source-bound CAD annotation required')
        raw = entity.dxf.text if entity.dxftype() == 'TEXT' else entity.plain_text()
        need(proof['binding'] == annotations['binding'] and raw == proof['raw'] == lines[identity]['raw'],
             'Actual CAD/source reading differs')
        need(proof['polygon_px'] == lines[identity]['polygon_px'], 'Actual annotation polygon differs')
        need(proof['visible'] == visible(doc, entity), 'Actual annotation visibility differs')
        by_id[identity] = entity, proof
    _, raw = cv2.threshold(packet['gray'], 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    pixels, archive = raster(doc, shape), raster(doc, shape, True)
    mask = np.zeros(shape, bool)
    accepted, refused, readings = [], [], {}
    foreign_boxes = []
    for entity in doc.modelspace():
        if not visible(doc, entity) or entity.dxftype() == 'SOLID':
            continue
        need(entity.dxftype() in {'LINE', 'ARC', 'CIRCLE', 'LWPOLYLINE', 'POLYLINE', 'TEXT',
                                  'MTEXT', 'DIMENSION', 'LEADER', 'POINT', 'SPLINE', 'ELLIPSE'},
             'Unsupported foreign visible entity')
        box = bbox.extents([entity], fast=True)
        need(box.has_data, 'No bounded foreign geometry')
        lo = np.array(list(box.extmin)[:2], float) - 2.5
        hi = np.array(list(box.extmax)[:2], float) + 2.5
        need(np.isfinite(lo).all() and np.isfinite(hi).all(), 'Nonfinite foreign geometry')
        foreign_boxes.append((lo, hi))
    for proposal in certificate['candidates']:
        if cancelled():
            raise InterruptedError('Cancelled source text publication')
        identity = proposal['ocr_line_id']; row = before[identity]; line = lines[identity]
        try:
            need(identity in by_id, 'Original hidden annotation absent from current CAD')
            entity, proof = by_id[identity]
            need(not visible(doc, entity) and not row['visible'] and entity.dxftype() == 'TEXT'
                 and not entity.dxf.get('invisible', 0), 'Existing hidden single-line TEXT required')
            need(not row['conflict'] and not row['orientation_uncertain'] and not row['consumed_by_dimension'],
                 'Unsafe original glyph plan')
            full = row['full_components']
            owned = np.isin(labels, full) & (raw > 0)
            need(bool(full) and owned.any(), 'Whole source glyphs required')
            need(not np.any(owned & (protected | (ownership > 0) | mask)), 'Protected or already owned glyph')
            need(not np.any(owned & np.isin(packet['roles'], [1, 2, 3, 4, 5, 7, 8, 9])), 'Nontext source role')
            need(np.array_equal(owned, owned & polygon_mask(shape, line['polygon_px'])), 'Glyph outside original OCR polygon')
            need(np.all(owned <= pixels) and not np.any(owned & archive), 'Glyph is not exclusive actual visible residual')
            points_by_component = []
            for component in full:
                x, y, w, h, _ = map(int, stats[component])
                need(x > 0 and y > 0 and x+w < shape[1] and y+h < shape[0], 'Boundary-censored glyph')
                yy, xx = np.nonzero(labels[y:y+h, x:x+w] == component)
                points_by_component.append(np.c_[xx+x, yy+y].astype(float))
            need(shape_veto(points_by_component, np.asarray(line['polygon_px'][1])-line['polygon_px'][0]) is None,
                 'Source glyph shape veto')
            exempt = {identity} | set(proposal['exempt_fragment_ids'])
            for other, value in lines.items():
                if other not in exempt:
                    need(not np.any(owned & polygon_mask(shape, value['polygon_px'])), 'Foreign OCR polygon intersects glyph')
            yy, xx = np.nonzero(owned); points = np.c_[xx, shape[0]-1-yy]
            for lo, hi in foreign_boxes:
                need(not np.any(np.all((points >= lo) & (points <= hi), axis=1)), 'Actual foreign CAD geometry intersects glyph')
            for solid in doc.modelspace().query('SOLID'):
                if not visible(doc, solid):
                    continue
                l, t, r, b = solid_rectangle(solid, shape)
                if owned[t:b, l:r].any():
                    need(solid.dxf.layer in SOURCE_LAYERS and not solid.has_extension_dict and not solid.xdata,
                         'Foreign or decorated residual object')
            # Keep each proven mechanism's original one-crop policy. Margin
            # rulings stay outside the whole-glyph crop; no recrop on refusal.
            if proposal['mechanism'] in {'digital_margin_ruling', 'quantized_polygon_boundary_ruling'}:
                glyph_points = np.concatenate(points_by_component)
                low = np.floor(glyph_points.min(0)).astype(int)-2
                high = np.ceil(glyph_points.max(0)).astype(int)+3
                crop = [*map(int, low), *map(int, high)]
            else:
                p = np.asarray(line['polygon_px'], float)
                crop = [int(math.floor(p[:, 0].min())), int(math.floor(p[:, 1].min())),
                        int(math.ceil(p[:, 0].max()))+1, int(math.ceil(p[:, 1].max()))+1]
            evidence = native_rereader(line, crop, working_sha)
            readings[identity] = deepcopy(evidence)
            need(_native_confirmed(evidence, line, source_sha, working_sha), 'Native source did not confirm exact Unicode raw')
            mask |= owned
            accepted.append({**proposal, 'handle': entity.dxf.handle, 'native_crop_working': crop,
                             'glyph_pixels': int(owned.sum()), 'glyph_mask_sha256': sha(owned)})
        except ValueError as exc:
            refused.append(dict(ocr_line_id=identity, mechanism=proposal['mechanism'], reason=str(exc)))
    need(context_sha(packet, annotations, ownership, metadata) == certificate['input_context_sha256'], 'Source changed during qualification')
    if accepted:
        need('TEXT_DRAFT' in doc.layers and not doc.layers.get('TEXT_DRAFT').is_off()
             and not doc.layers.get('TEXT_DRAFT').is_frozen(), 'Visible text layer required')
        need('ANNOTATION_SOURCE_REVIEW' in doc.layers and doc.layers.get('ANNOTATION_SOURCE_REVIEW').is_off(), 'Hidden source archive required')
    touched = []
    for entity in doc.modelspace().query('SOLID'):
        if visible(doc, entity):
            l, t, r, b = solid_rectangle(entity, shape)
            if mask[t:b, l:r].any():
                touched.append(entity.dxf.handle)
    report = dict(schema=SCHEMA, source_sha256=source_sha, working_source_sha256=working_sha,
                  CAD_context_sha256=document_sha(doc), certificate=certificate, native_readings=readings,
                  accepted=accepted, refused=refused, touched_SOLID_handles=touched,
                  glyph_pixels=int(mask.sum()), mask_sha256=sha(mask),
                  native_queries=len(readings), raw_or_font_or_layout_changed=False,
                  source_role_or_geometry_changed=False, reference_values_used=False)
    report['qualification_sha256'] = object_sha(report)
    return mask, report


def apply(doc, mask, report):
    """Commit the fully checked mask to the caller's independent candidate doc."""
    need(object_sha({k: v for k, v in report.items() if k != 'qualification_sha256'}) == report['qualification_sha256'],
         'Publication evidence changed')
    need(document_sha(doc) == report['CAD_context_sha256'], 'Actual CAD changed before publication')
    need(sha(mask) == report['mask_sha256'], 'Glyph mask changed')
    model = doc.modelspace(); shape = mask.shape
    before_visible, before_archive = raster(doc, shape), raster(doc, shape, True)
    removed = set(report['touched_SOLID_handles'])
    promoted = {r['handle'] for r in report['accepted']}
    changed_records = {doc.entitydb[h].get_extension_dict()[APPID].dxf.handle for h in promoted}
    before_tags = {h: object_sha(tags(e)) for h, e in doc.entitydb.items()
                   if e.is_alive and h not in removed | promoted | changed_records}
    for handle in removed:
        entity = doc.entitydb[handle]; l, t, r, b = solid_rectangle(entity, shape)
        for left, top, right, bottom in merged_runs(~mask[t:b, l:r]):
            copied = entity.copy()
            x0, x1 = l+left-.5, l+right-.5
            y0, y1 = shape[0]-.5-(t+bottom), shape[0]-.5-(t+top)
            for index, point in enumerate([(x0, y0), (x1, y0), (x0, y1), (x1, y1)]):
                setattr(copied.dxf, 'vtx'+str(index), point)
            model.add_entity(copied)
        model.delete_entity(entity)
    # Bounded batches retain exact global coordinates on large source sheets.
    for top in range(0, shape[0], 64):
        _solids(model, mask[top:top+64], shape[0]-top, 'ANNOTATION_SOURCE_REVIEW')
    for row in report['accepted']:
        entity = doc.entitydb[row['handle']]; old = provenance(entity)
        history = dict(schema=SCHEMA, original_annotation=deepcopy(old), original_snapshot=snapshot(entity),
                       qualification_sha256=report['qualification_sha256'], proposal=deepcopy(row),
                       native_source_evidence=deepcopy(report['native_readings'][row['ocr_line_id']]))
        entity.dxf.layer = 'TEXT_DRAFT'
        update_provenance(entity, {**old, 'visible': True, 'reason': None, 'source_text_publication': history})
    need(np.array_equal(raster(doc, shape), before_visible & ~mask), 'Visible source partition changed')
    need(np.array_equal(raster(doc, shape, True), before_archive | mask), 'Source archive partition changed')
    for handle, checksum in before_tags.items():
        need(handle in doc.entitydb and object_sha(tags(doc.entitydb[handle])) == checksum, 'Foreign CAD tag changed')
    return dict(promoted_handles=sorted(promoted), glyph_pixels=int(mask.sum()),
                foreign_entitydb_tags_preserved=len(before_tags), source_partition_XOR=0,
                changed_annotation_XRECORD_handles=sorted(changed_records))


def publish_file(source_dxf, target_dxf, packet, annotations, ownership, metadata, protected,
                 source_sha, native_rereader, *, cancelled=lambda: False):
    """Small integration entry point; never overwrite a baseline or output."""
    target_dxf = Path(target_dxf)
    need(not target_dxf.exists() and Path(source_dxf).resolve() != target_dxf.resolve(), 'New candidate output required')
    doc = ezdxf.readfile(source_dxf)
    mask, report = prepare(doc, packet, annotations, ownership, metadata, protected, source_sha,
                           native_rereader, cancelled=cancelled)
    if not report['accepted']:
        return {**report, 'status': 'NO_GAIN', 'written': False}
    result = apply(doc, mask, report)
    expected = {r['handle']: (snapshot(doc.entitydb[r['handle']]), provenance(doc.entitydb[r['handle']]))
                for r in report['accepted']}
    doc.saveas(target_dxf)
    reopened = ezdxf.readfile(target_dxf); audit = reopened.audit()
    need(not audit.errors and not audit.fixes and reopened.units == 0, 'Published DXF requires repair')
    for handle, value in expected.items():
        entity = reopened.entitydb[handle]
        need(object_sha([snapshot(entity), provenance(entity)]) == object_sha(value) and visible(reopened, entity),
             'Published annotation readback differs')
    need(np.array_equal(raster(doc, mask.shape), raster(reopened, mask.shape)) and
         np.array_equal(raster(doc, mask.shape, True), raster(reopened, mask.shape, True)), 'Saved source partition differs')
    verified = verify_saved(source_dxf, target_dxf, mask, report, result)
    return {**report, 'status': 'SOURCE_BOUND_TEXT_PUBLISHED', 'written': True, 'result': result,
            'readback': verified, 'audit_errors': 0, 'audit_fixes': 0}


def verify_saved(source_dxf, target_dxf, mask, report, result):
    """Independent comparison of the actual two saved complete CAD graphs."""
    before, after = ezdxf.readfile(source_dxf), ezdxf.readfile(target_dxf)
    old = {h: e for h, e in before.entitydb.items() if e.is_alive}
    new = {h: e for h, e in after.entitydb.items() if e.is_alive}
    removed = set(report['touched_SOLID_handles'])
    promoted = set(result['promoted_handles'])
    changed = set(result['changed_annotation_XRECORD_handles'])
    need(set(old)-set(new) == removed, 'Saved DXF removed an unrelated entity')
    exempt = set()
    for doc in (before, after):
        meta = doc.rootdict.get('EZDXF_META')
        if meta is not None:
            for name in ('CREATED_BY_EZDXF', 'WRITTEN_BY_EZDXF'):
                entity = meta.get(name)
                if entity is not None:
                    exempt.add(entity.dxf.handle)
    preserved = 0
    for handle, entity in old.items():
        if handle not in removed | promoted | changed | exempt:
            need(tags(entity) == tags(new[handle]), 'Saved foreign CAD graph changed: '+handle)
            preserved += 1
    for handle in promoted:
        a, b = old[handle], new[handle]
        need(b.dxf.all_existing_dxf_attribs() == {**a.dxf.all_existing_dxf_attribs(), 'layer': 'TEXT_DRAFT'},
             'Saved text raw, layout or style changed')
        old_proof, new_proof = provenance(a), provenance(b)
        need({k: v for k, v in new_proof.items() if k != 'source_text_publication'} ==
             {**old_proof, 'visible': True, 'reason': None}, 'Original annotation evidence lost')
        history = new_proof['source_text_publication']
        need(history['original_annotation'] == old_proof and history['original_snapshot'] == snapshot(a),
             'Original annotation history differs')
        need(history['qualification_sha256'] == report['qualification_sha256'] and
             history['native_source_evidence'] == report['native_readings'][old_proof['ocr_line_id']],
             'Saved source qualification differs')
        need(not visible(before, a) and visible(after, b), 'Exact saved visibility gain required')
    shape = mask.shape
    need(np.array_equal(raster(after, shape), raster(before, shape) & ~mask), 'Saved visible source partition differs')
    need(np.array_equal(raster(after, shape, True), raster(before, shape, True) | mask), 'Saved source archive differs')
    def attrs(entity):
        return {k: v for k, v in entity.dxf.all_existing_dxf_attribs().items()
                if k not in {'handle', 'owner', 'vtx0', 'vtx1', 'vtx2', 'vtx3'}}
    for handle in set(new)-set(old):
        entity = new[handle]
        need(entity.dxftype() == 'SOLID', 'Only exact source splits and archives may be added')
        l, t, r, b = solid_rectangle(entity, shape)
        if entity.dxf.layer == 'ANNOTATION_SOURCE_REVIEW':
            need(not visible(after, entity) and mask[t:b, l:r].all(), 'Foreign source archived')
        else:
            need(entity.dxf.layer in SOURCE_LAYERS and not mask[t:b, l:r].any(), 'Duplicated visible glyph')
            matches = []
            for old_handle in removed:
                parent = old[old_handle]; ll, tt, rr, bb = solid_rectangle(parent, shape)
                if ll <= l < r <= rr and tt <= t < b <= bb and attrs(parent) == attrs(entity):
                    matches.append(old_handle)
            need(len(matches) == 1, 'Split does not inherit one exact original rectangle')
    volatile = {'$TDCREATE', '$TDUPDATE', '$TDUCREATE', '$TDUUPDATE', '$FINGERPRINTGUID', '$VERSIONGUID', '$HANDSEED'}
    need(set(before.header.varnames()) == set(after.header.varnames()), 'Saved header fields differ')
    for key in before.header.varnames():
        if key not in volatile:
            need(before.header[key] == after.header[key], 'Saved unrelated header differs: '+key)
    need(int(after.header['$HANDSEED'], 16) > max(int(h, 16) for h in new)
         and int(after.header['$HANDSEED'], 16) >= int(before.header['$HANDSEED'], 16), 'Invalid saved next handle')
    for doc in (before, after):
        audit = doc.audit()
        need(not audit.errors and not audit.fixes and doc.units == 0, 'Saved DXF requires repair')
    return dict(foreign_entitydb_objects_tags_exact=preserved, source_partition_XOR=0,
                newly_visible_TEXT=len(promoted), removed_residual_SOLID=len(removed),
                added_source_SOLID=len(set(new)-set(old)), all_old_text_raw_and_layout_exact=True,
                audit_errors=0, audit_fixes=0)
