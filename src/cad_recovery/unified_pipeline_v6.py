"""Sealed C12, explicit source-bound recovery, then exact residual compaction."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import shutil
import time

from .unified_contract_v6 import ROOT, NAME, ProcessingOptions, resolve_profile, validate_binding
from .defense_postprocess_v1 import apply_page
from .retained_numerical_runtime_v1 import workspace_location
from .unified_pipeline_v4 import _run_base, _verified_base, _copy_baseline, _inside
from .compact_residual_v3 import convert, ARCHIVE
from .candidate_runtime_binding_v1 import observed
from .dataset_layout_v1 import digest, read
from .pipeline import write_json
from .service_profiles_v9.storage import Storage
from .dch_candidate_pipeline_v11 import validate_public as validate_c12_public
from .paired_dimension_integration_v1 import cad_counts
from .annotation_style_v1 import render_review_dxf

RESIDUAL_LAYERS = {'PART_CV','DIMENSION_LINES_CV','EXTENSION_LINES_CV','LEADERS_CV','AXES_CV',
    'TEXT_INK','FRAME_CV','TITLE_GRID_CV','HATCH_STROKES_CV','GEOMETRY_CV','THIN_GEOMETRY_CV','UNRESOLVED_INK'}


def _refresh(output,page,receipt):
    import ezdxf
    from .native_annotation_export_v1 import APPID as ANNOTATION_APPID, provenance
    artifacts=page['artifacts'];dxf=output/artifacts['dxf'];counts=cad_counts(ezdxf.readfile(dxf))
    render_review_dxf(dxf,output/artifacts['dxf_preview'])
    summary=page['demo_export']
    summary.update(counts)
    summary.update(dxf_sha256=digest(dxf),preview_sha256=digest(output/artifacts['dxf_preview']),
        source_reference_layer=None,source_reference_initially_hidden=False,
        source_reference_archive=receipt['diagnostic_original']['path'],
        compact_residual=deepcopy(receipt),unresolved_ink_preserved=True,preview_rendered_from_dxf=True)
    write_json(output/artifacts['demo_export'],summary)
    ann=read(output/artifacts['native_annotations'])
    ann.update(dxf_sha256=summary['dxf_sha256'],counts=counts['modelspace_counts'],
        visible_counts=counts['visible_modelspace_counts'],source_ink_layer=None,annotation_source_layer=None,
        source_archive=receipt['diagnostic_original'],compact_residual=deepcopy(receipt))
    component=read(_inside(output,receipt['postprocess_receipt']['path']))
    text=next(row['result'] for row in component['components'] if row['name']=='text')
    promoted={row['ocr_line_id'] for row in text.get('accepted',[])} if text.get('written') else set()
    if promoted:
        published={}
        for entity in ezdxf.readfile(dxf).modelspace().query('TEXT MTEXT'):
            if entity.has_xdata(ANNOTATION_APPID):
                proof=provenance(entity)
                if proof.get('ocr_line_id') in promoted:
                    identity=proof['ocr_line_id']
                    if identity in published:raise ValueError('Duplicate published native OCR identity')
                    published[identity]={**proof,'handle':entity.dxf.handle,'type':entity.dxftype()}
        if set(published)!=promoted:raise ValueError('Published text evidence missing from final CAD')
        changed=set()
        for index,row in enumerate(ann['annotations']):
            identity=row.get('ocr_line_id')
            if identity in promoted:
                if row.get('visible') or identity in changed:raise ValueError('Annotation publication was not unique')
                if (row.get('handle')!=published[identity]['handle']
                    or row.get('type')!=published[identity]['type']):
                    raise ValueError('Published annotation handle/type changed')
                ann['annotations'][index]={**row,**published[identity]};changed.add(identity)
        if changed!=promoted:raise ValueError('Published text absent from baseline annotation ledger')
        pixels=component['statistics']['annotation_pixels_transferred']
        if pixels>ann['residual_pixels']:raise ValueError('Text transferred more than the residual pixel count')
        ann['annotation_replaced_pixels']+=pixels
        ann['residual_pixels']-=pixels
    all_counts=counts['modelspace_counts'];shown=counts['visible_modelspace_counts']
    ann['native_text_count']=all_counts.get('TEXT',0)
    ann['native_mtext_count']=all_counts.get('MTEXT',0)
    ann['visible_text_count']=shown.get('TEXT',0)+shown.get('MTEXT',0)
    review_text_count=ann['native_text_count']+ann['native_mtext_count']-ann['visible_text_count']
    if 'review_text_count' in ann:ann['review_text_count']=review_text_count
    partitions=tuple(ann[key] for key in ('geometry_replaced_pixels','annotation_replaced_pixels','residual_pixels'))
    if min(partitions)<0 or sum(partitions)!=ann['source_pixels']:
        raise ValueError('Postprocess annotation pixel partition differs')
    summary.update(visible_text_count=ann['visible_text_count'],review_text_count=review_text_count,
                   annotation_replaced_pixels=ann['annotation_replaced_pixels'],residual_pixels=ann['residual_pixels'])
    ann['defense_postprocess']=dict(receipt=receipt['postprocess_receipt'],statistics=component['statistics'],
                                    original_annotation_evidence_retained_in_C12=True)
    summary['defense_postprocess']=ann['defense_postprocess']
    write_json(output/artifacts['demo_export'],summary)
    write_json(output/artifacts['native_annotations'],ann)


def _postprocess_and_compact(base_output,output,report,binding,source_path):
    pages=[];changed={'report.json','profile-contract.json','profile-artifacts.json','runtime-binding.json','evidence-inventory.json'}
    for page in report['pages']:
        index=page['page_index'];artifacts=page['artifacts']
        changed.add(f'page-{index+1:03d}-report.json')
        if page.get('search_completeness') is not None:changed.add(artifacts['search_completeness'])
        if page['status']=='failed':continue
        source=_inside(base_output,artifacts['dxf'])
        candidate_folder=output/'private/defense-postprocess'/f'page-{index+1:03d}'
        candidate=candidate_folder/'candidate.dxf'
        packet=_inside(base_output,f'private/page-{index+1:03d}')
        component=apply_page(source,candidate,packet,source_path,binding)
        if (component['profile_sha256']!=binding['sha256']
            or component['baseline_dxf_sha256']!=digest(source)
            or component['output_dxf_sha256']!=digest(candidate)
            or component['source_sha256']!=report['source_sha256']
            or not component['baseline_unchanged']):
            raise ValueError('Postprocess source, profile or output identity differs')
        write_json(candidate_folder/'receipt.json',component)
        folder=output/'private/compact-residual'/f'page-{index+1:03d}'
        receipt=convert(candidate,folder,*page['demo_export']['working_size_px'],RESIDUAL_LAYERS)
        shutil.copyfile(folder/'working.dxf',_inside(output,artifacts['dxf']))
        diagnostic=folder/'diagnostic-original.dxf';proof=folder/'receipt.json'
        record=dict(page_index=index,receipt=dict(path=proof.relative_to(output).as_posix(),sha256=digest(proof)),
            postprocess_receipt=dict(path=(candidate_folder/'receipt.json').relative_to(output).as_posix(),
                                     sha256=digest(candidate_folder/'receipt.json')),
            baseline_dxf=dict(path=source.relative_to(output).as_posix(),sha256=digest(source)),
            postprocess_candidate=dict(path=candidate.relative_to(output).as_posix(),sha256=digest(candidate)),
            recognition_gain=bool(component['recognition_gain']),
            diagnostic_original=dict(path=diagnostic.relative_to(output).as_posix(),sha256=digest(diagnostic)),
            input_residual_SOLID=sum(r['input_SOLID'] for r in receipt['layers']),
            output_residual_HATCH=sum(r['output_HATCH'] for r in receipt['layers']),
            remaining_pixel_SOLID=0,source_pixel_XOR=0,native_tags_blocks_unchanged=True,
            compaction_invariant_scope='postprocessed_candidate_to_compact_output')
        if record['output_residual_HATCH']>record['input_residual_SOLID']:
            raise ValueError('Residual fragmentation increased')
        _refresh(output,page,record)
        record['published_dxf']=dict(path=artifacts['dxf'],sha256=digest(output/artifacts['dxf']))
        record['published_preview']=dict(path=artifacts['dxf_preview'],sha256=digest(output/artifacts['dxf_preview']))
        pages.append(record)
        changed.update(artifacts[key] for key in ('dxf','dxf_preview','demo_export','native_annotations'))
    unchanged=[]
    for source in sorted(base_output.rglob('*')):
        if not source.is_file():continue
        name=source.relative_to(base_output).as_posix()
        if name in changed:continue
        published=_inside(output,name);checksum=digest(source)
        if digest(published)!=checksum or published.stat().st_size!=source.stat().st_size:
            raise ValueError('Undeclared ancestor payload changed: '+name)
        unchanged.append(dict(path=name,sha256=checksum,size_bytes=source.stat().st_size))
    return dict(schema_version='unified-defense-transfer/1.0',profile_sha256=binding['sha256'],
        source_sha256=report['source_sha256'],base_profile_sha256=binding['numerical_base_profile_sha256'],
        numerical_payload_bytes_unchanged=False,recognition_gain=any(p['recognition_gain'] for p in pages),changed=sorted(changed),
        unchanged_files=unchanged,pages=pages)


def validate_public(output,report,binding):
    import ezdxf
    from .native_annotation_export_v1 import provenance
    from .paired_dimension_integration_v1 import visible
    output=Path(output);validate_c12_public(output,report,binding)
    record=report['defense_recovery_integration']['proof'];path=_inside(output,record['path'])
    if digest(path)!=record['sha256']:raise ValueError('Compact proof changed')
    proof=read(path)
    if (proof['schema_version']!='unified-defense-transfer/1.0' or proof['profile_sha256']!=binding['sha256']
        or proof['source_sha256']!=report['source_sha256'] or proof['base_profile_sha256']!=binding['numerical_base_profile_sha256']
        or proof['pages']!=report['defense_recovery_integration']['pages']):raise ValueError('Defense proof identity differs')
    names=[]
    for row in proof['unchanged_files']:
        target=_inside(output,row['path']);names.append(row['path'])
        if target.stat().st_size!=row['size_bytes'] or digest(target)!=row['sha256']:raise ValueError('Ancestor payload changed')
    if len(set(names))!=len(names):raise ValueError('Duplicate ancestor payload')
    for page in proof['pages']:
        for key in ('receipt','diagnostic_original','published_dxf','published_preview','postprocess_receipt','postprocess_candidate','baseline_dxf'):
            row=page[key]
            if digest(_inside(output,row['path']))!=row['sha256']:raise ValueError('Compact payload changed: '+key)
        component=read(_inside(output,page['postprocess_receipt']['path']))
        if (component['profile_sha256']!=binding['sha256']
            or component['source_sha256']!=report['source_sha256']
            or component['baseline_dxf_sha256']!=page['baseline_dxf']['sha256']
            or component['output_dxf_sha256']!=page['postprocess_candidate']['sha256']
            or not component['baseline_unchanged']
            or bool(component['recognition_gain'])!=page['recognition_gain']):
            raise ValueError('Postprocess proof identity differs')
        receipt=read(_inside(output,page['receipt']['path']))
        if (receipt['source_pixel_XOR']!=0 or receipt['remaining_pixel_SOLID']!=0 or not receipt['native_blocks_unchanged']
            or receipt['source_sha256']!=page['diagnostic_original']['sha256']
            or receipt['working_sha256']!=page['published_dxf']['sha256']):raise ValueError('Compact invariants differ')
        published=next(row for row in report['pages'] if row['page_index']==page['page_index'])
        ann=read(_inside(output,published['artifacts']['native_annotations']))
        doc=ezdxf.readfile(_inside(output,published['artifacts']['dxf']))
        counts=cad_counts(doc);shown=counts['visible_modelspace_counts'];all_counts=counts['modelspace_counts']
        visible_text=shown.get('TEXT',0)+shown.get('MTEXT',0)
        review_text=all_counts.get('TEXT',0)+all_counts.get('MTEXT',0)-visible_text
        summary=published['demo_export']
        if (ann['visible_text_count']!=visible_text or summary['visible_text_count']!=visible_text
            or summary['review_text_count']!=review_text
            or ('review_text_count' in ann and ann['review_text_count']!=review_text)
            or any(summary[key]!=ann[key] for key in ('annotation_replaced_pixels','residual_pixels'))):
            raise ValueError('Public annotation counts or pixel partition metadata differ')
        for row in ann['annotations']:
            if 'source_text_publication' not in row:continue
            entity=doc.entitydb.get(row.get('handle'))
            if entity is None or entity.dxftype()!=row.get('type') or not visible(doc,entity):
                raise ValueError('Published annotation handle/type/visibility differs from actual CAD')
            actual=provenance(entity)
            if any(row.get(key)!=value for key,value in actual.items()):
                raise ValueError('Published annotation ledger differs from actual CAD provenance')
    return True


def complete_from_base(request_path,output,options,*,models=None,expected_binding=None):
    tick=time.perf_counter();options=ProcessingOptions.model_validate(options)
    binding=validate_binding(NAME,expected_binding) if expected_binding else resolve_profile()
    output=Path(output).resolve();workspace_location(ROOT,output)
    if output.name!='output':raise ValueError('Owned attempt/output required')
    request_path=Path(request_path).resolve();request_path.relative_to(output/'private/c12-baseline')
    if (output/'report.json').exists() or (output.parent/'result-manifest.json').exists():raise FileExistsError('Result already exists')
    source=Path(read(request_path)['source']).resolve()
    request,base_report,_=_verified_base(request_path,source,options)
    report=deepcopy(base_report);base_output=Path(request['output'])
    _copy_baseline(base_output,output)
    write_json(output/'private/c12-compact-parent-report.json',base_report)
    proof=_postprocess_and_compact(base_output,output,report,binding,source)
    write_json(output/'defense-transfer.json',proof)
    report['processing_profile']=binding;report['processing_options']=options.model_dump()
    report['public_API_IO_boundary']=binding['retained_numerical_runtime']
    report['parameters'].update(profile=NAME,profile_version='unified/6.0')
    report['processing_execution']['interface_contract']='retained_C12_source_recovery_compact_public_API/6.0'
    report['dch_candidate']['scope']='unchanged sealed C12 inference; explicit postprocess has separate evidence'
    report['paired_dimension_integration']['scope']='unchanged C12 annotation evidence; hashes refer to sealed ancestor'
    report['defense_recovery_integration']=dict(version='1.0',base_attempt_identity=request['_worker_identity'],
        base_request=str(request_path.relative_to(output)),base_profile_sha256=request['profile_binding']['sha256'],
        base_manifest_sha256=digest(request_path.parent/'result-manifest.json'),base_conversion_count=1,
        pages=proof['pages'],proof=dict(path='defense-transfer.json',sha256=digest(output/'defense-transfer.json')),
        recognition_gain=proof['recognition_gain'],quality_scope='explicit source-bound postprocess with exact residual compaction',Web_updated=False)
    from .search_completeness_v1 import validate as validate_coverage
    for page in report['pages']:
        coverage=page.get('search_completeness')
        if coverage is not None:
            coverage['profile_sha256']=binding['sha256'];validate_coverage(coverage,report,page)
            write_json(output/page['artifacts']['search_completeness'],coverage)
        write_json(output/f"page-{page['page_index']+1:03d}-report.json",page)
    report['elapsed_seconds']=base_report.get('elapsed_seconds',0)+time.perf_counter()-tick
    report['processing_execution']['elapsed_seconds']=report['elapsed_seconds']
    runtime=dict(schema_version='unified-numerical-observed/6.0',profile_sha256=binding['sha256'],
        local_modules=observed(ROOT,binding['code']),base_post_seal=read(request_path.parent/'runtime-after-seal.json'))
    write_json(output/'runtime-binding.json',runtime)
    report['runtime_binding_verification']=dict(report='runtime-binding.json',sha256=digest(output/'runtime-binding.json'),
        observed_local_modules=len(runtime['local_modules']),local_closure_verified=True)
    write_json(output/'profile-contract.json',binding);write_json(output/'report.json',report)
    write_json(output/'profile-artifacts.json',dict(schema_version='profile-artifacts/unified/6.0',source_sha256=report['source_sha256'],
        profile_sha256=binding['sha256'],files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size)
            for p in sorted(output.iterdir()) if p.is_file() and p.suffix in ('.json','.png','.dxf') and p.name!='profile-artifacts.json']))
    validate_public(output,report,binding);validate_binding(NAME,binding);_verified_base(request_path,source,options)
    storage=Storage(SimpleNamespace(root=output.parent))
    summary=dict(status=report['status'],page_count=report['page_count'],processing_profile=binding,
        processing_options=options.model_dump(),limitations=report['limitations'],
        pages=[{k:v for k,v in p.items() if k in ('page_index','status','issues','demo_export','native_analysis')} for p in report['pages']])
    manifest=storage.seal(output.parent,summary);storage.manifest(dict(status='completed',manifest=manifest))
    if digest(source)!=request['input_sha256']:raise ValueError('Source changed while sealing')
    validate_binding(NAME,binding);observed(ROOT,binding['code'])
    write_json(output.parent/'unified-result.json',dict(schema_version='unified-numerical-result/6.0',manifest=manifest,
        source_sha256=request['input_sha256'],profile_sha256=binding['sha256'],complete=True,production_admitted=False,Web_updated=False))
    return report


def run_profile(source,output,options=None,*,models=None,expected_binding=None):
    options=ProcessingOptions.model_validate(options or {})
    binding=validate_binding(NAME,expected_binding) if expected_binding else resolve_profile()
    source,output=Path(source).resolve(),Path(output).resolve();workspace_location(ROOT,output)
    if output.name!='output' or output.exists():raise ValueError('New owned attempt/output required')
    output.mkdir(parents=True);models=Path(models or ROOT/'artifacts/models/ppocr-v5').resolve()
    request=_run_base(source,output,options,models)
    return complete_from_base(request,output,options.model_dump(),expected_binding=binding)
