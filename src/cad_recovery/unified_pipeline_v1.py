"""One exact C12 conversion followed by explicit, source-owned CAD additions."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import os
import shutil
import subprocess
import sys
import time

import cv2
import ezdxf

from .candidate_runtime_binding_v1 import observed
from .dataset_layout_v1 import digest, read
from .dch_candidate_contract_v12 import CANDIDATE, ProcessingOptions as C12Options, resolve_profile as c12_binding
from .dch_candidate_pipeline_v11 import validate_public as validate_c12_public
from .pipeline import write_json
from .service_profiles_v9.storage import Storage
from .unified_annotation_candidates_v1 import propose
from .unified_arc_candidates_v1 import propose as propose_arcs
from .unified_page_finalizer_v1 import load_c12_page, finalize_page, counts
from .unified_contract_v1 import ROOT, NAME, ProcessingOptions, resolve_profile, validate_binding

# Only stdlib is imported before entering the frozen numerical child. The parent
# adapter is never imported into that child's measured C12 module set.
BOOTSTRAP = (
    "import os,runpy,sys;from pathlib import Path;root=Path(sys.argv[1]).resolve();"
    "request=Path(sys.argv[2]).resolve();sys.path[:0]=[str(root/'runtime/algorithm-deps')];"
    "os.chdir(root);sys.argv=[str(root/'scripts/service_dch_candidate_v12.py'),'--request',str(request)];"
    "runpy.run_path(sys.argv[0],run_name='__main__')"
)


def _environment(models):
    environment = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME'):
        environment.pop(key, None)
    environment.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONIOENCODING='utf8',
                       CAD_DEMO_OCR_MODELS=str(models))
    return environment


def _run_base(source, output, options, models):
    storage = output/'private/c12-baseline'
    identity = {key:str(uuid4()) for key in ('request_id','job_id','run_id','attempt_id')}
    identity['version'] = 1
    attempt = storage/'attempts'/identity['attempt_id']
    attempt.mkdir(parents=True, exist_ok=False)
    request = dict(source=str(source), input_sha256=digest(source), output=str(attempt/'output'),
                   options={**options.model_dump(), 'profile':CANDIDATE}, profile_binding=c12_binding(),
                   _worker_identity=identity, _artifact_storage=str(storage))
    path = attempt/'request.json'
    write_json(path, request)
    with (attempt/'child.log').open('xb') as log:
        completed = subprocess.run([sys.executable,'-I','-S','-B','-c',BOOTSTRAP,str(ROOT),str(path)],
            cwd=ROOT, env=_environment(models), stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError('C12 baseline failed; inspect '+str(attempt/'child.log'))
    return path


def _verified_base(request_path, source, options):
    request_path = Path(request_path).resolve()
    request = read(request_path)
    base = c12_binding()
    if (request['profile_binding'] != base or Path(request['source']).resolve() != source
            or request['input_sha256'] != digest(source)
            or C12Options.model_validate(request['options']).model_dump() != {**options.model_dump(), 'profile':CANDIDATE}):
        raise ValueError('C12 attempt does not match the requested source, options and exact ancestor')
    if read(request_path.parent/'status.json') != {'ok':True}:
        raise ValueError('C12 attempt is not complete')
    receipt = read(request_path.parent/'sealed-result.json')
    if receipt['identity'] != request['_worker_identity']:
        raise ValueError('C12 sealed identity differs')
    storage = Storage(SimpleNamespace(root=Path(request['_artifact_storage']).resolve()))
    manifest_path, manifest = storage.manifest(dict(status='completed', manifest=receipt['manifest']))
    if manifest_path.parent != request_path.parent:
        raise ValueError('C12 seal refers to another attempt')
    folder = Path(request['output']).resolve()
    if folder != request_path.parent/'output':
        raise ValueError('Unexpected C12 output location')
    report = read(folder/'report.json')
    validate_c12_public(folder, report, base)
    after_seal = read(request_path.parent/'runtime-after-seal.json')
    if (after_seal['identity'] != request['_worker_identity'] or after_seal['manifest'] != receipt['manifest']
            or after_seal['profile_sha256'] != base['sha256'] or after_seal['local_closure_verified'] is not True):
        raise ValueError('C12 post-seal local runtime check is absent')
    return request, report, manifest


def _recognizer(models):
    engine = None

    def recognize(gray):
        nonlocal engine
        from .ocr_engine import LocalOCREngine, _offline_backend_scope
        from rapidocr.ch_ppocr_rec.typings import TextRecInput
        if engine is None:
            engine = LocalOCREngine(models)
        with _offline_backend_scope():
            output = engine._backend.text_rec(TextRecInput(img=cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                                                          return_word_box=False))
        return (output.txts[0], float(output.scores[0])) if output.txts else ('', 0.)
    return recognize


def _copy_baseline(base_output, output):
    for path in base_output.iterdir():
        if path.name == 'evidence-inventory.json':
            continue  # The combined result gets its own fresh inventory and seal.
        target = output/path.name
        if path.is_dir():
            shutil.copytree(path, target, dirs_exist_ok=True)
        else:
            if target.exists():
                raise FileExistsError(target)
            shutil.copyfile(path, target)


def validate_public(output, report, binding):
    validate_c12_public(output, report, binding)
    for page in report['pages']:
        if 'unified_finalization' not in page['artifacts']:
            continue
        doc = ezdxf.readfile(output/page['artifacts']['dxf'])
        proof = read(output/page['artifacts']['unified_finalization'])
        ann = read(output/page['artifacts']['native_annotations'])
        if proof['profile_sha256'] != binding['sha256'] or proof['dxf_sha256'] != digest(output/page['artifacts']['dxf']):
            raise ValueError('Unified finalization identity differs')
        actual = counts(doc)
        if any(page['demo_export'][key] != value for key, value in actual.items()):
            raise ValueError('Unified public native/visible counts differ')
        if ann['counts'] != actual['modelspace_counts'] or ann['dxf_sha256'] != proof['dxf_sha256']:
            raise ValueError('Unified annotation ledger differs from actual CAD')
        for item in proof['masks'].values():
            if digest(output/item['path']) != item['sha256']:
                raise ValueError('Unified source partition mask changed')
    return True


def complete_from_base(request_path, output, options, *, models=None, expected_binding=None):
    """Resume one recorded sealed C12 attempt; never run or relabel historical CAD."""
    tick = time.perf_counter()
    options = ProcessingOptions.model_validate(options)
    binding = validate_binding(NAME, expected_binding) if expected_binding else resolve_profile()
    output = Path(output).resolve()
    output.relative_to(ROOT)
    if output.name != 'output':
        raise ValueError('Owned attempt/output directory required for sealing')
    request_path = Path(request_path).resolve()
    request_path.relative_to(output/'private/c12-baseline')
    if (output/'report.json').exists() or (output.parent/'result-manifest.json').exists():
        raise FileExistsError('Unified output already exists')
    source = Path(read(request_path)['source']).resolve()
    request, base_report, base_manifest = _verified_base(request_path, source, options)
    report = deepcopy(base_report)
    _copy_baseline(Path(request['output']), output)
    write_json(output/'private/c12-unified-parent-report.json', base_report)
    recognize = _recognizer(models or ROOT/'artifacts/models/ppocr-v5')
    additions = []
    for page in report['pages']:
        if page['status'] == 'failed' or 'native_annotations' not in page['artifacts']:
            additions.append(dict(page_index=page['page_index'], status='not_applicable', reason='no_native_raster_page'))
            continue
        # Observations keep the exact paths sealed into C12's annotation
        # provenance. Only final CAD publication operates on the cloned output.
        state = load_c12_page(Path(request['output']), page, ROOT)
        result = propose(state['packet'], state['annotations'], state['doc'],
            residual=state['residual'], geometry_owned=state['geometry_owned'], annotation_owned=state['annotation_owned'],
            paired_relations=state['paired_relations'], paired_transfer=state['paired_transfer'],
            consumed_ocr_line_ids=state['annotation_report']['consumed_ocr_line_ids'], recognize=recognize)
        arc_result = propose_arcs(state['packet'], state['annotations'], state['doc'])
        proof = finalize_page(output, page, state['packet'], state['annotations'], result, binding,
                              arc_repairs=arc_result)
        additions.append(dict(page_index=page['page_index'], status='completed', new_dimensions=proof['new_dimensions'],
                              coverage=result['coverage'], rejections=result['rejections'],
                              arc_joins=len(arc_result['operations']), arc_coverage=arc_result['coverage'],
                              arc_rejections=arc_result['rejections']))
    report['processing_profile'] = binding
    report['processing_options'] = options.model_dump()
    report['parameters'].update(profile=NAME, profile_version='unified/1.0')
    report['processing_execution']['interface_contract'] = 'isolated_C12_then_explicit_unified_finalization/1.0'
    report['dch_candidate']['scope'] = 'unchanged C12 ancestor before unified additions'
    report['paired_dimension_integration']['scope'] = 'unchanged C12 ancestor; its DXF hashes refer to the sealed base'
    report['unified_integration'] = dict(version='1.0', base_attempt_identity=request['_worker_identity'],
        base_request=str(request_path.relative_to(output)), base_manifest_sha256=digest(request_path.parent/'result-manifest.json'),
        base_profile_sha256=request['profile_binding']['sha256'], base_conversion_count=1, pages=additions,
        source_CAD_used_in_inference=False, quality_admitted=False, Web_updated=False, manual_CAD_verified=False,
        base_elapsed_seconds=base_report.get('elapsed_seconds'), supplemental_elapsed_seconds=time.perf_counter()-tick)
    report['elapsed_seconds'] = base_report.get('elapsed_seconds', 0) + time.perf_counter()-tick
    report['processing_execution']['elapsed_seconds'] = report['elapsed_seconds']
    from .search_completeness_v1 import validate as validate_coverage
    for page in report['pages']:
        coverage = page.get('search_completeness')
        if coverage is not None:
            coverage['profile_sha256'] = binding['sha256']
            validate_coverage(coverage, report, page)
            write_json(output/page['artifacts']['search_completeness'], coverage)
        write_json(output/f"page-{page['page_index']+1:03d}-report.json", page)
    runtime = dict(schema_version='unified-numerical-observed/1.0', profile_sha256=binding['sha256'],
        local_modules=observed(ROOT, binding['code']), base_post_seal=read(request_path.parent/'runtime-after-seal.json'),
        full_release_runtime_qualified=False)
    write_json(output/'runtime-binding.json', runtime)
    report['runtime_binding_verification'] = dict(report='runtime-binding.json', sha256=digest(output/'runtime-binding.json'),
        observed_local_modules=len(runtime['local_modules']), local_closure_verified=True)
    write_json(output/'profile-contract.json', binding)
    write_json(output/'report.json', report)
    write_json(output/'profile-artifacts.json', dict(schema_version='profile-artifacts/unified/1.0',
        source_sha256=report['source_sha256'], profile_sha256=binding['sha256'],
        files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size) for p in sorted(output.iterdir())
               if p.is_file() and p.suffix in ('.json','.png','.dxf') and p.name != 'profile-artifacts.json']))
    validate_public(output, report, binding)
    validate_binding(NAME, binding)
    # Revalidate the immutable ancestor after all page operations.
    _verified_base(request_path, source, options)
    storage = Storage(SimpleNamespace(root=output.parent))
    summary = dict(status=report['status'], page_count=report['page_count'], processing_profile=binding,
                   processing_options=options.model_dump(), limitations=report['limitations'],
                   pages=[{k:v for k,v in p.items() if k in ('page_index','status','issues','demo_export','native_analysis')}
                          for p in report['pages']])
    manifest = storage.seal(output.parent, summary)
    storage.manifest(dict(status='completed',manifest=manifest))
    if digest(source) != request['input_sha256'] or report['source_sha256'] != request['input_sha256']:
        raise ValueError('Source changed while sealing the unified result')
    validate_binding(NAME, binding)
    observed(ROOT, binding['code'])
    write_json(output.parent/'unified-result.json', dict(schema_version='unified-numerical-result/1.0',
        manifest=manifest, source_sha256=request['input_sha256'], profile_sha256=binding['sha256'], complete=True,
        production_admitted=False, Web_updated=False))
    return report


def run_profile(source, output, options=None, *, models=None, expected_binding=None):
    options = ProcessingOptions.model_validate(options or {})
    binding = validate_binding(NAME, expected_binding) if expected_binding else resolve_profile()
    source, output = Path(source).resolve(), Path(output).resolve()
    output.relative_to(ROOT)
    if output.name != 'output' or output.exists():
        raise ValueError('New owned attempt/output directory required')
    output.mkdir(parents=True)
    models = Path(models or ROOT/'artifacts/models/ppocr-v5').resolve()
    request = _run_base(source, output, options, models)
    return complete_from_base(request, output, options.model_dump(), models=models, expected_binding=binding)
