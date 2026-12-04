"""Add a finite dimension component to a fresh C8 page and refresh its ledger."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import shutil
import time
import ezdxf
import numpy as np
from PIL import Image
from .dataset_layout_v1 import read, digest
from .pipeline import write_json
from .native_annotation_inputs_v1 import load_inputs
from .paired_linear_relations_v1 import produce
from .paired_dimension_fresh_evidence_v1 import collect
from .paired_dimension_transfer_v1 import transfer
from .annotation_style_v1 import render_review_dxf


def visible(document, entity):
    layer = document.layers.get(entity.dxf.layer)
    return not (layer.is_off() or layer.is_frozen() or entity.dxf.get('invisible', 0))


def cad_counts(document):
    all_entities = list(document.modelspace())
    shown = [e for e in all_entities if visible(document, e)]
    return dict(modelspace_counts=dict(Counter(e.dxftype() for e in all_entities)),
        layer_counts=dict(Counter(e.dxf.layer for e in all_entities)),
        visible_modelspace_counts=dict(Counter(e.dxftype() for e in shown)),
        visible_layer_counts=dict(Counter(e.dxf.layer for e in shown)))


def refresh_page(output, page, result, baseline_annotation_report):
    """Report actual post-transfer entities, not stale C8 counts/hashes."""
    output = Path(output)
    document = ezdxf.readfile(output/page['artifacts']['dxf'])
    counts = cad_counts(document)
    shown = counts['visible_modelspace_counts']; all_counts = counts['modelspace_counts']
    summary = deepcopy(page['demo_export'])
    n = result['new_visible_dimensions']
    ann = deepcopy(baseline_annotation_report)
    ann.update(schema_version='native-cad-annotations/paired-dimension-integration/1.0',
        counts=all_counts, visible_counts=shown,
        native_text_count=all_counts.get('TEXT', 0), native_mtext_count=all_counts.get('MTEXT', 0),
        visible_text_count=shown.get('TEXT', 0)+shown.get('MTEXT', 0),
        native_dimension_count=all_counts.get('DIMENSION', 0),
        native_leader_count=all_counts.get('LEADER', 0)+all_counts.get('MULTILEADER', 0),
        dxf_sha256=digest(output/page['artifacts']['dxf']), paired_dimension_transfer=result,
        geometry_replaced_pixels=ann['geometry_replaced_pixels']-result['transferred_native_pixels'],
        annotation_replaced_pixels=ann['annotation_replaced_pixels']+result['transferred_native_pixels']+result['consumed_residual_pixels'],
        residual_pixels=ann['residual_pixels']-result['consumed_residual_pixels'])
    if (min(ann[k] for k in ('geometry_replaced_pixels', 'annotation_replaced_pixels', 'residual_pixels')) < 0
            or sum(ann[k] for k in ('geometry_replaced_pixels', 'annotation_replaced_pixels', 'residual_pixels')) != ann['source_pixels']):
        raise ValueError('Post-transfer source partition differs')
    ann['source_partition_exact'] = True
    ann['baseline_geometry_summary'] = deepcopy(ann.get('geometry'))
    ann['geometry'] = dict(object_count=sum(shown.get(k, 0) for k in ('LINE','ARC','CIRCLE','LWPOLYLINE','SPLINE','ELLIPSE','HATCH')),
        kind_counts={k.lower():shown[k] for k in ('LINE','ARC','CIRCLE','LWPOLYLINE','SPLINE','ELLIPSE','HATCH') if k in shown},
        scope='visible post-transfer native geometry; archived source counted separately')
    by_handle = {r['handle']: r for r in ann['annotations']}
    for ledger in result['ledger']:
        old = by_handle[ledger['text_handle']]
        old.update(visible=False, reason='replaced_by_bound_DIMENSION_literal',
            archived_layer=document.entitydb[ledger['text_handle']].dxf.layer)
        entity = document.entitydb[ledger['dimension_handle']]
        ann['annotations'].append(dict(**ledger['dimension_proof'], handle=entity.dxf.handle,
            type=entity.dxftype(), layer=entity.dxf.layer))
        ann['consumed_ocr_line_ids'] = sorted(set(ann['consumed_ocr_line_ids']) |
            {r['ocr_line_id'] for r in ledger['dimension_proof']['observed_texts']})
    summary.update(**counts, dxf_sha256=ann['dxf_sha256'],
        preview_sha256=digest(output/page['artifacts']['dxf_preview']),
        native_text_count=ann['native_text_count'], native_mtext_count=ann['native_mtext_count'],
        visible_text_count=ann['visible_text_count'],
        review_text_count=all_counts.get('TEXT', 0)+all_counts.get('MTEXT', 0)-ann['visible_text_count'],
        automatic_dimensions=shown.get('DIMENSION', 0),
        review_dimensions=all_counts.get('DIMENSION', 0)-shown.get('DIMENSION', 0),
        native_dimensions=bool(all_counts.get('DIMENSION', 0)),
        native_leaders=ann['native_leader_count'],
        geometry_entity_count=sum(shown.get(k, 0) for k in ('LINE','ARC','CIRCLE','LWPOLYLINE','SPLINE','ELLIPSE','HATCH')),
        residual_pixels=ann['residual_pixels'], annotation_replaced_pixels=ann['annotation_replaced_pixels'],
        paired_dimensions=dict(report=page['artifacts']['paired_dimensions'], new_visible_dimensions=n,
            physical_units_confirmed=False, associative_to_contour=False, source_partition_exact=True),
        candidate_revision='11.0', manual_CAD_verified=False, trueview_gui_verified=False)
    page['demo_export'] = summary
    write_json(output/page['artifacts']['demo_export'], summary)
    write_json(output/page['artifacts']['native_annotations'], ann)
    guard = read(output/page['artifacts']['source_binding_guard'])
    guard['paired_dimension_transfer'] = dict(report=page['artifacts']['paired_dimensions'],
        source_intervals_accounted=True, model_refitted=False, native_pixels=result['transferred_native_pixels'],
        residual_pixels=result['consumed_residual_pixels'], physical_units_confirmed=False)
    write_json(output/page['artifacts']['source_binding_guard'], guard)


def apply(source, output, page, binding, models):
    tick = time.perf_counter()
    source, output = Path(source), Path(output)
    if page['status'] == 'failed' or source.suffix.lower() != '.png':
        return dict(status='not_applicable', reason='single_PNG_component_only', elapsed_seconds=time.perf_counter()-tick)
    stem = f"page-{page['page_index']+1:03d}"
    work = output/'private'/stem/'paired-dimensions'
    work.mkdir(parents=True, exist_ok=False)
    public = page['artifacts']
    baseline = work/'baseline.dxf'
    shutil.copyfile(output/public['dxf'], baseline)
    shutil.copyfile(output/public['dxf_preview'], work/'baseline-preview.png')
    ann = read(output/public['native_annotations'])
    write_json(work/'baseline-native-annotations.json', ann)
    write_json(work/'baseline-page.json', deepcopy(page))
    for name in ('demo_export', 'source_binding_guard'):
        shutil.copyfile(output/public[name], work/('baseline-'+name+'.json'))
    packet, _, annotations, refs, _ = load_inputs(Path(__file__).resolve().parents[2],
        output/'private'/stem/'experimental', output/public['ocr_report'])
    relations = produce(packet, annotations)
    write_json(work/'relations.json', relations)
    evidence = collect(source, work/'fresh-evidence', packet, annotations, relations,
        read(output/'input-adaptation.json'), read(output/public['report']),
        expected_source_sha256=digest(source), expected_ocr_models=binding['ocr']['models'], models=models)
    base = output/'private'/stem/'native-cad-v5'
    with Image.open(base/'geometry-base-ownership.png') as image:
        owners = np.asarray(image).copy()
    with Image.open(base/'geometry-base-removed.png') as image:
        removed = np.asarray(image.convert('L')) > 0
    with Image.open(base/'annotated-residual.png') as image:
        residual = np.asarray(image.convert('L')) > 0
    if not np.array_equal(owners > 0, removed):
        raise ValueError('Original native owner and removed masks differ')
    result, mask, native = transfer(baseline, work/'transferred.dxf', packet, annotations, relations,
        geometry_report=read(base/'geometry-base-objects.json'), owner_labels=owners,
        residual=residual, text_evidence=evidence, source_sha=digest(source))
    Image.fromarray(mask.astype('uint8')*255).save(work/'consumed-residual.png')
    Image.fromarray(native.astype('uint8')*255).save(work/'transferred-native.png')
    shutil.copyfile(work/'transferred.dxf', output/public['dxf'])
    if result['new_visible_dimensions']:
        render_review_dxf(output/public['dxf'], output/public['dxf_preview'])
    result.update(baseline_dxf=str(baseline), baseline_dxf_sha256=digest(baseline),
        dxf_sha256=digest(output/public['dxf']), source_sha256=digest(source), input_references=refs,
        elapsed_seconds=time.perf_counter()-tick, historical_predictions_used=False,
        native_evidence_sha256=digest(work/'fresh-evidence/evidence.json'))
    name = stem+'-paired-dimensions.json'
    public['paired_dimensions'] = name
    write_json(output/name, result)
    refresh_page(output, page, result, ann)
    return dict(status='completed', new_visible_dimensions=result['new_visible_dimensions'],
        baseline_dxf_sha256=digest(baseline), dxf_sha256=result['dxf_sha256'],
        elapsed_seconds=result['elapsed_seconds'], fresh_native_evidence=True)
