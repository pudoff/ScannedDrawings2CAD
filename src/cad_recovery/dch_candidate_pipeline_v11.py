"""Fresh C8 original conversion, finite dimension transfer, coherent artifacts."""
from pathlib import Path
import time
from . import dch_candidate_pipeline_v8 as base
from .dch_candidate_contract_v8 import resolve_profile as resolve_base
from .dch_candidate_contract_v11 import ROOT, ProcessingOptions, resolve_profile, validate_binding
from .paired_dimension_integration_v1 import apply, cad_counts
from .dataset_layout_v1 import digest, read
from .pipeline import write_json


def validate_public(output, report, binding):
    """Actual public CAD/preview and the worker contract must tell one story."""
    import ezdxf
    from .profile_pipeline_v1 import validate_result
    from .search_completeness_v1 import validate
    output = Path(output)
    if report['processing_profile'] != binding or read(output/'profile-contract.json') != binding:
        raise ValueError('Public processing binding differs')
    validate_result(output, report, binding)
    for page in report['pages']:
        if page['status'] == 'failed':
            continue
        summary = page['demo_export']
        if summary != read(output/page['artifacts']['demo_export']):
            raise ValueError('Page/public CAD summaries differ')
        for field, key in [('dxf_sha256','dxf'), ('preview_sha256','dxf_preview')]:
            if summary[field] != digest(output/page['artifacts'][key]):
                raise ValueError('Public CAD/preview digest differs')
        if 'paired_dimensions' in page['artifacts']:
            counts = cad_counts(ezdxf.readfile(output/page['artifacts']['dxf']))
            if any(summary[k] != value for k, value in counts.items()):
                raise ValueError('Public native/visible counts differ from actual DXF')
            ann = read(output/page['artifacts']['native_annotations'])
            if ann['dxf_sha256'] != summary['dxf_sha256'] or ann['counts'] != counts['modelspace_counts']:
                raise ValueError('Native annotation ledger differs from actual CAD')
        coverage = page.get('search_completeness')
        if coverage is not None:
            validate(coverage, report, page)
    manifest = read(output/'profile-artifacts.json')
    if manifest['profile_sha256'] != binding['sha256'] or manifest['source_sha256'] != report['source_sha256']:
        raise ValueError('Public artifact manifest identity differs')
    for item in manifest['files']:
        path = output/item['name']
        if path.stat().st_size != item['size_bytes'] or digest(path) != item['sha256']:
            raise ValueError('Public artifact manifest is stale')
    return True


def run_profile(source, output, options, *, models=None, expected_binding=None, identity=None):
    tick = time.perf_counter()
    options = ProcessingOptions.model_validate(options)
    binding = validate_binding(options.profile, expected_binding) if expected_binding else resolve_profile(options.profile)
    original = resolve_base(options.profile)
    if (original['sha256'] != binding['base_candidate_sha256']
            or original['core_binding'] != binding['core_binding']):
        raise ValueError('C8 numerical/core binding differs')
    report = base.run_profile(source, output, options.model_dump(), models=models,
        expected_binding=original, identity=identity)
    output = Path(output).resolve()
    write_json(output/'private/c8-baseline-report.json', report)
    additions = [apply(source, output, p, binding, models or ROOT/'artifacts/models/ppocr-v5') for p in report['pages']]
    report['processing_profile'] = binding
    report['dch_candidate'].update(version='11.0', base_candidate_sha256=original['sha256'],
        CV_changed=False, OCR_changed=True, CAD_export_changed=True, quality_admitted=False, Web_updated=False)
    report['parameters']['profile_version'] = 'dch/11.0'
    report['processing_execution'].update(interface_contract='CLI_and_worker_share_DCH_candidate/11.0',
        elapsed_seconds=time.perf_counter()-tick)
    report['elapsed_seconds'] = time.perf_counter()-tick
    report['paired_dimension_integration'] = dict(version='1.0', base='C8', pages=additions,
        fresh_original_conversion=True, fresh_native_literal_context=True, historical_predictions_used=False,
        source_CAD_used_in_inference=False, production_admitted=False, physical_units_confirmed=False)
    if digest(Path(source)) != report['source_sha256']:
        raise ValueError('Original source changed')
    from .search_completeness_v1 import validate
    for page in report['pages']:
        coverage = page.get('search_completeness')
        if coverage is not None:
            coverage['profile_sha256'] = binding['sha256']
            validate(coverage, report, page)
            write_json(output/page['artifacts']['search_completeness'], coverage)
        write_json(output/f"page-{page['page_index']+1:03d}-report.json", page)
    write_json(output/'profile-contract.json', binding)
    write_json(output/'report.json', report)
    write_json(output/'profile-artifacts.json', dict(schema_version='profile-artifacts/dch/11.0',
        profile_sha256=binding['sha256'], source_sha256=report['source_sha256'],
        files=[dict(name=p.name, sha256=digest(p), size_bytes=p.stat().st_size)
            for p in sorted(output.iterdir()) if p.is_file() and p.name != 'profile-artifacts.json'
            and p.suffix in ('.json','.png','.dxf')]))
    validate_public(output, report, binding)
    return report
