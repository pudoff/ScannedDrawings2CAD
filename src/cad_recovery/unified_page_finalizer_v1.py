"""One final DXF and one source-ink partition for C12 plus checked dimensions.

Historical native-v5 masks and paired-transfer evidence stay immutable. Counts
are derived from current masks and read-back entities, never decremented twice.
Only a completely validated private staging set can replace public page files.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import os
import shutil

import cv2
import ezdxf
import numpy as np
from PIL import Image
from ezdxf.lldxf.tagwriter import TagCollector

from .annotation_style_v1 import render_review_dxf
from .dataset_layout_v1 import digest, encoded, read
from .grid_role_revision_v1 import sha
from .native_annotation_export_v1 import provenance
from .native_annotation_inputs_v1 import load_inputs
from .native_dimension_recovery_v1 import write_dimension
from .part_admission_v1 import object_sha

SCHEMA = 'unified-page-finalization/1.0'
GEOMETRY_TYPES = ('LINE', 'ARC', 'CIRCLE', 'LWPOLYLINE', 'SPLINE', 'ELLIPSE', 'HATCH')


def _inside(output, name):
    if Path(name).is_absolute():
        raise ValueError('Relative page artifact path required')
    path = (Path(output)/name).resolve()
    path.relative_to(Path(output).resolve())
    return path


def _mask(path, shape):
    with Image.open(path) as image:
        value = np.asarray(image).copy()
    if value.ndim != 2 or value.shape != shape:
        raise ValueError('Source mask frame differs: ' + str(path))
    return value > 0


def visible(doc, entity):
    layer = doc.layers.get(entity.dxf.layer)
    return not (layer.is_off() or layer.is_frozen() or entity.dxf.get('invisible', 0))


def counts(doc):
    entities = list(doc.modelspace())
    shown = [entity for entity in entities if visible(doc, entity)]
    return dict(modelspace_counts=dict(Counter(e.dxftype() for e in entities)),
                layer_counts=dict(Counter(e.dxf.layer for e in entities)),
                visible_modelspace_counts=dict(Counter(e.dxftype() for e in shown)),
                visible_layer_counts=dict(Counter(e.dxf.layer for e in shown)))


def _check_partition(ink, geometry, annotation, residual):
    if any(mask.dtype != bool or mask.shape != ink.shape for mask in (geometry, annotation, residual)):
        raise ValueError('Aligned boolean source partitions required')
    if (np.any(geometry & annotation) or np.any(geometry & residual) or np.any(annotation & residual)
            or not np.array_equal(geometry | annotation | residual, ink)):
        raise ValueError('Source ink is missing or multiply owned')
    return dict(source_pixels=int(ink.sum()), geometry_replaced_pixels=int(geometry.sum()),
                annotation_replaced_pixels=int(annotation.sum()), residual_pixels=int(residual.sum()))


def _solid_mask(doc, shape, *, source=False):
    from .residual_text_publication_v1 import solid_rectangle
    result = np.zeros(shape, bool)
    for entity in doc.modelspace().query('SOLID'):
        if source:
            if entity.dxf.layer != 'SOURCE_INK':
                continue
            if visible(doc, entity):
                raise ValueError('Source ink reference must remain hidden')
        elif not visible(doc, entity):
            continue
        left, top, right, bottom = solid_rectangle(entity, shape)
        if result[top:bottom, left:right].any():
            raise ValueError('Overlapping source pixel rectangles')
        result[top:bottom, left:right] = True
    return result


def load_c12_partition(output, page, gray):
    """Reconstruct current C12 ownership from native-v5 plus paired deltas once."""
    output = Path(output).resolve()
    stem = f"page-{page['page_index']+1:03d}"
    base = output/'private'/stem/'native-cad-v5'
    artifacts = page['artifacts']
    names = {key: _inside(output, artifacts[key]) for key in ('dxf', 'dxf_preview', 'native_annotations', 'demo_export')}
    annotation = read(names['native_annotations'])
    if gray.ndim != 2 or gray.dtype != np.uint8 or annotation['source_pixel_sha256'] != sha(gray):
        raise ValueError('Native page raster binding differs')
    shape = gray.shape
    geometry = _mask(base/'geometry-base-removed.png', shape)
    owned = _mask(base/'annotated-replaced.png', shape)
    residual = _mask(base/'annotated-residual.png', shape)
    with Image.open(base/'geometry-base-ownership.png') as image:
        labels = np.asarray(image).copy()
    if labels.shape != shape or not np.array_equal(labels > 0, geometry):
        raise ValueError('Original geometry owner labels differ from replaced ink')
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1] > 0
    _check_partition(ink, geometry, owned, residual)
    dependencies = [*names.values(), base/'geometry-base-removed.png', base/'annotated-replaced.png',
                    base/'annotated-residual.png', base/'geometry-base-ownership.png']
    if 'source_binding_guard' in artifacts:
        dependencies.append(_inside(output, artifacts['source_binding_guard']))
    paired = relations = None
    if 'paired_dimensions' in artifacts:
        paired_path = _inside(output, artifacts['paired_dimensions'])
        paired = read(paired_path)
        work = output/'private'/stem/'paired-dimensions'
        native_path, residual_path = work/'transferred-native.png', work/'consumed-residual.png'
        taken_native, taken_residual = _mask(native_path, shape), _mask(residual_path, shape)
        if (paired['native_mask_sha256'] != sha(taken_native) or paired['residual_mask_sha256'] != sha(taken_residual)
                or paired['transferred_native_pixels'] != int(taken_native.sum())
                or paired['consumed_residual_pixels'] != int(taken_residual.sum())
                or paired['source_pixel_sha256'] != sha(gray)
                or paired['dxf_sha256'] != digest(names['dxf'])):
            raise ValueError('Paired source transfer evidence differs')
        if (np.any(taken_native & ~geometry) or np.any(taken_residual & ~residual)
                or np.any(taken_native & taken_residual)):
            raise ValueError('Paired transfer claims unavailable source ink')
        if (sum(row['native_source_pixels'] for row in paired['ledger']) != int(taken_native.sum()) or
                sum(row['residual_source_pixels'] for row in paired['ledger']) != int(taken_residual.sum())):
            raise ValueError('Paired ledger source accounting differs')
        geometry &= ~taken_native
        owned |= taken_native | taken_residual
        residual &= ~taken_residual
        relations = read(work/'relations.json')
        dependencies += [paired_path, native_path, residual_path, work/'relations.json']
    partition = _check_partition(ink, geometry, owned, residual)
    if any(annotation[key] != value for key, value in partition.items()):
        raise ValueError('Current C12 annotation counts differ from source partition')
    doc = ezdxf.readfile(names['dxf'])
    audit = doc.audit()
    if audit.errors or audit.fixes or doc.units != 0:
        raise ValueError('Unitless audited C12 baseline required')
    actual = counts(doc)
    summary = read(names['demo_export'])
    if (page['demo_export'] != summary or annotation['dxf_sha256'] != digest(names['dxf'])
            or summary['dxf_sha256'] != digest(names['dxf'])
            or summary['preview_sha256'] != digest(names['dxf_preview'])
            or annotation['counts'] != actual['modelspace_counts']):
        raise ValueError('C12 public page does not describe the current DXF')
    for key in actual:
        if key in summary and summary[key] != actual[key]:
            raise ValueError('C12 visible/native counts differ from DXF')
    if not np.array_equal(_solid_mask(doc, shape), residual):
        raise ValueError('C12 visible residual differs from reconstructed source partition')
    if not np.array_equal(_solid_mask(doc, shape, source=True), ink):
        raise ValueError('C12 hidden source ink is incomplete')
    return dict(doc=doc, geometry_owned=geometry, annotation_owned=owned, residual=residual, source_ink=ink,
                annotation_report=annotation, paired_transfer=paired, paired_relations=relations,
                baseline_dxf_sha256=digest(names['dxf']),
                dependencies={p.relative_to(output).as_posix():digest(p) for p in dependencies})


def load_c12_page(output, page, root):
    """Load bound observations and immutable current C12 ownership for propose()."""
    output, root = Path(output).resolve(), Path(root).resolve()
    output.relative_to(root)
    stem = f"page-{page['page_index']+1:03d}"
    packet, protection, annotations, refs, extra = load_inputs(root, output/'private'/stem/'experimental',
                                                              _inside(output, page['artifacts']['ocr_report']))
    state = load_c12_partition(output, page, packet['gray'])
    return dict(state, packet=packet, protection=protection, annotations=annotations, refs=refs, extra=extra)


def _tags(entity):
    return repr(TagCollector.dxftags(entity))


def _preserved(doc, native, references, archived_layers):
    for handle, tags in native.items():
        entity = doc.entitydb.get(handle)
        if entity is None:
            raise ValueError('Existing native object was removed')
        if handle in archived_layers:
            archived_layer = entity.dxf.layer
            entity.dxf.layer = archived_layers[handle]
            current = _tags(entity)
            entity.dxf.layer = archived_layer
        else:
            current = _tags(entity)
        if current != tags:
            raise ValueError('Existing native object changed unexpectedly')
    if any(doc.entitydb.get(handle) is None or _tags(doc.entitydb[handle]) != tags
           for handle, tags in references.items()):
        raise ValueError('Hidden original source evidence changed')


def _publish(output, stage, files):
    """Replace a validated page set or restore the exact previous files on failure."""
    backup = stage/'backup'
    backup.mkdir()
    previous, changed = {}, []
    for index, name in enumerate(files):
        target = _inside(output, name)
        previous[name] = target.is_file()
        if previous[name]:
            shutil.copyfile(target, backup/str(index))
    try:
        for name in files:
            target = _inside(output, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage/'files'/name, target)
            changed.append(name)
    except Exception:
        for name in reversed(changed):
            target = _inside(output, name)
            index = files.index(name)
            if previous[name]:
                shutil.copyfile(backup/str(index), target)
            else:
                target.unlink()
        raise


def finalize_page(output, page, packet, annotations, result, binding, *, render=True, arc_repairs=None):
    """Apply accepted dimensions only, then refresh all page artifacts together.

    The caller owns the document-level report, runtime binding and artifact seal.
    Rejected proposals never mutate CAD or consume ink. Repeated publication of
    the same page is refused instead of applying any source decrement twice.
    """
    from .unified_annotation_candidates_v1 import document_digest, proposal_digest
    from .residual_text_publication_v1 import consume_residual
    output = Path(output).resolve()
    stem = f"page-{page['page_index']+1:03d}"
    stage = output/'private'/stem/'unified-finalization'
    if stage.exists() or 'unified_finalization' in page['artifacts']:
        raise FileExistsError('Page already finalized or has an unfinished finalization: ' + str(stage))
    state = load_c12_partition(output, page, packet['gray'])
    doc, shape = state['doc'], packet['gray'].shape
    if (result['baseline_doc_sha256'] != document_digest(doc) or result['source_pixel_sha256'] != sha(packet['gray'])
            or result['binding'] != annotations['binding']):
        raise ValueError('Stale or foreign dimension proposals')
    for key in ('residual', 'geometry_owned', 'annotation_owned'):
        if result['mask_sha256'][key] != sha(state[key]):
            raise ValueError('Dimension proposals use another source partition')
    operations, proposals, masks = result['operations'], result['proposals'], result['masks']
    if len(operations) != len(proposals) or len(operations) != len(masks):
        raise ValueError('Unaligned dimension operations')
    claim = np.zeros(shape, bool)
    text_transfers = {}
    annotation_handles = {row['handle'] for row in state['annotation_report']['annotations']}
    for index, (operation, proposal, mask) in enumerate(zip(operations, proposals, masks)):
        if (operation['proposal_index'] != index or operation['proposal_sha256'] != proposal_digest(proposal)
                or operation['kind'] != proposal['kind']
                or operation['head_ids'] != [head['id'] for head in proposal['heads']]
                or operation['ocr_line_ids'] != ([] if 'local_ocr' in proposal['label'] else [proposal['label']['id']])
                or mask.shape != shape or mask.dtype != bool or operation['residual_claim_sha256'] != sha(mask)
                or operation['residual_pixels'] != int(mask.sum())):
            raise ValueError('Dimension operation differs from its checked proposal')
        if np.any(mask & ~state['residual']) or np.any(mask & claim):
            raise ValueError('Dimension operations overlap or claim owned source ink')
        claim |= mask
        for transfer in operation['text_transfer']:
            handle = transfer['handle']
            entity = doc.entitydb.get(handle)
            if (handle in text_transfers or handle not in annotation_handles or entity is None
                    or entity.dxftype() not in ('TEXT', 'MTEXT')):
                raise ValueError('Duplicate or absent text transfer')
            literal = entity.dxf.text if entity.dxftype() == 'TEXT' else entity.plain_text()
            proof = provenance(entity)
            if (not visible(doc, entity) or entity.dxf.layer != transfer['original_layer']
                    or literal != transfer['literal'] or proof['ocr_line_id'] != transfer['ocr_line_id']
                    or object_sha(proof) != transfer['provenance_sha256']):
                raise ValueError('Transferred text no longer matches bound evidence')
            text_transfers[handle] = transfer
    if not np.array_equal(claim, result['total_mask']):
        raise ValueError('Total dimension source claim differs')
    if len({op['id'] for op in operations}) != len(operations):
        raise ValueError('Duplicate accepted dimension operation')
    baseline_native = {e.dxf.handle:_tags(e) for e in doc.modelspace() if e.dxftype() != 'SOLID'}
    original_reference = {e.dxf.handle:_tags(e) for e in doc.modelspace().query('SOLID') if not visible(doc, e)}
    if text_transfers and ('TEXT_REVIEW' not in doc.layers or not doc.layers.get('TEXT_REVIEW').is_off()):
        raise ValueError('Existing hidden text review layer required')
    # Both producers are bound to the same untouched C12 document. ARC application
    # checks that binding before dimension/text/residual modifications start.
    arc_changes = dict(ledger=[], handle_map={}, archived=[])
    if arc_repairs is not None:
        from .unified_arc_candidates_v1 import apply_checked
        arc_changes = apply_checked(doc, packet['gray'], arc_repairs)
    archived_layers = {row['handle']:row['original_layer'] for row in arc_changes['archived']}
    archived_layers.update({handle:row['original_layer'] for handle, row in text_transfers.items()})
    # All modifications happen in this private document.
    consume_residual(doc, claim, shape)
    for handle in text_transfers:
        doc.entitydb[handle].dxf.layer = 'TEXT_REVIEW'
    emitted, anchor_remaps = [], []
    for index, proposal in enumerate(proposals):
        proposal = deepcopy(proposal)
        old_anchor = proposal.get('anchor_handle')
        if old_anchor in arc_changes['handle_map']:
            proposal['anchor_handle'] = arc_changes['handle_map'][old_anchor]
            anchor_remaps.append(dict(proposal_index=index, original_handle=old_anchor,
                                      replacement_handle=proposal['anchor_handle']))
        emitted.append(write_dimension(doc, proposal, shape[0], annotations['binding']))
    geometry = state['geometry_owned'].copy()
    owned, residual = state['annotation_owned'] | claim, state['residual'] & ~claim
    partition = _check_partition(state['source_ink'], geometry, owned, residual)
    _preserved(doc, baseline_native, original_reference, archived_layers)
    stage.mkdir(parents=True)
    files = []
    def destination(name):
        _inside(output, name)
        path = stage/'files'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name not in files:
            files.append(name)
        return path
    updated = deepcopy(page)
    artifacts = updated['artifacts']
    target = destination(artifacts['dxf'])
    modified = bool(operations or arc_changes['ledger'])
    if modified:
        doc.saveas(target)
    else:
        shutil.copyfile(_inside(output, artifacts['dxf']), target)
    reopened = ezdxf.readfile(target)
    audit = reopened.audit()
    if audit.errors or audit.fixes:
        raise ValueError('Final DXF requires repair')
    _preserved(reopened, baseline_native, original_reference, archived_layers)
    if any(provenance(reopened.entitydb[row['handle']]) != row for row in emitted):
        raise ValueError('Native dimension proof changed on save')
    if (not np.array_equal(_solid_mask(reopened, shape), residual)
            or not np.array_equal(_solid_mask(reopened, shape, source=True), state['source_ink'])):
        raise ValueError('Final DXF residual or hidden source differs from its partition')
    preview = destination(artifacts['dxf_preview'])
    if modified:
        if not render:
            raise ValueError('Changed DXF requires a preview rendered from that DXF')
        render_review_dxf(target, preview)
    else:
        shutil.copyfile(_inside(output, artifacts['dxf_preview']), preview)
    actual = counts(reopened)
    all_counts, shown = actual['modelspace_counts'], actual['visible_modelspace_counts']
    ledger_name = stem+'-unified-finalization.json'
    artifacts['unified_finalization'] = ledger_name
    masks_info = {}
    for key, mask in (('geometry', geometry), ('annotation', owned), ('residual', residual), ('consumed', claim)):
        name = f'private/{stem}/unified-source-{key}.png'
        path = destination(name)
        Image.fromarray(mask.astype(np.uint8)*255).save(path)
        masks_info[key] = dict(path=name, sha256=digest(path), pixel_sha256=sha(mask), pixels=int(mask.sum()))
    proof = dict(schema_version=SCHEMA, source_pixel_sha256=sha(packet['gray']),
                 baseline_dxf_sha256=state['baseline_dxf_sha256'], dxf_sha256=digest(target),
                 preview_sha256=digest(preview), profile_sha256=binding['sha256'],
                 baseline_doc_sha256=result['baseline_doc_sha256'], binding=deepcopy(annotations['binding']),
                 proposal_coverage=deepcopy(result.get('coverage', {})), proposal_policy=deepcopy(result.get('policy', {})),
                 operations=deepcopy(operations), emitted=emitted, rejections=deepcopy(result['rejections']),
                 masks=masks_info, partition=partition, source_partition_exact=True,
                 native_geometry_changed=bool(arc_changes['ledger']), arc_repairs=arc_changes,
                 new_dimension_anchor_remaps=anchor_remaps, manual_CAD_verified=False,
                 new_dimensions=len(emitted), paired_transfer_applied_before_adapter=state['paired_transfer'] is not None,
                 paired_evidence_scope='immutable C12 baseline ancestry; not the final DXF checksum',
                 baseline_dependencies=state['dependencies'], audit_errors=0, audit_fixes=0)
    ledger_path = destination(ledger_name)
    ledger_path.write_bytes(encoded(proof))
    ann = deepcopy(state['annotation_report'])
    for row in ann['annotations']:
        if row['handle'] in text_transfers:
            row.update(visible=False, reason='replaced_in_unified_native_dimension', archived_layer='TEXT_REVIEW')
    ann['annotations'].extend(emitted)
    ann.update(**partition, counts=all_counts, visible_counts=shown, dxf_sha256=digest(target),
               native_text_count=all_counts.get('TEXT', 0), native_mtext_count=all_counts.get('MTEXT', 0),
               visible_text_count=shown.get('TEXT', 0)+shown.get('MTEXT', 0),
               native_dimension_count=all_counts.get('DIMENSION', 0),
               native_leader_count=all_counts.get('LEADER', 0)+all_counts.get('MULTILEADER', 0),
               consumed_ocr_line_ids=sorted(set(ann['consumed_ocr_line_ids']) |
                   {identity for op in operations for identity in op['ocr_line_ids']}),
               source_partition_exact=True, unified_finalization=dict(report=ledger_name, sha256=digest(ledger_path)))
    ann['geometry'] = dict(ann.get('geometry', {}), object_count=sum(shown.get(k, 0) for k in GEOMETRY_TYPES),
                           kind_counts={k.lower():shown[k] for k in GEOMETRY_TYPES if k in shown},
                           scope='visible final native geometry; archived source excluded')
    destination(artifacts['native_annotations']).write_bytes(encoded(ann))
    summary = updated['demo_export']
    summary.update(**actual, **partition, dxf_sha256=digest(target), preview_sha256=digest(preview),
                   native_text_count=ann['native_text_count'], native_mtext_count=ann['native_mtext_count'],
                   visible_text_count=ann['visible_text_count'],
                   review_text_count=ann['native_text_count']+ann['native_mtext_count']-ann['visible_text_count'],
                   automatic_dimensions=shown.get('DIMENSION', 0),
                   review_dimensions=all_counts.get('DIMENSION', 0)-shown.get('DIMENSION', 0),
                   native_dimensions=bool(all_counts.get('DIMENSION', 0)), native_leaders=ann['native_leader_count'],
                   geometry_entity_count=ann['geometry']['object_count'], candidate_revision='unified/1.0',
                   manual_CAD_verified=False, trueview_gui_verified=False, preview_rendered_from_dxf=True,
                   unified_finalization=ann['unified_finalization'])
    destination(artifacts['demo_export']).write_bytes(encoded(summary))
    if 'source_binding_guard' in artifacts:
        guard = read(_inside(output, artifacts['source_binding_guard']))
        guard['unified_finalization'] = dict(report=ledger_name, sha256=digest(ledger_path), dxf_sha256=digest(target),
                                            source_partition_exact=True, native_geometry_changed=bool(arc_changes['ledger']))
        destination(artifacts['source_binding_guard']).write_bytes(encoded(guard))
    destination(stem+'-report.json').write_bytes(encoded(updated))
    # Recheck dependencies immediately before public replacement; stale work cannot win.
    if any(digest(_inside(output, name)) != value for name, value in state['dependencies'].items()):
        raise ValueError('C12 page changed while finalization was prepared')
    _publish(output, stage, files)
    page.clear()
    page.update(updated)
    return proof
