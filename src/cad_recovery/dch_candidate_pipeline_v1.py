"""Full original intake/OCR/CAD with a separately bound continuation candidate."""
from contextlib import contextmanager,ExitStack
from pathlib import Path
from . import profile_evidence_bridge_v1 as base
from .dch_candidate_contract_v1 import ProcessingOptions,resolve_profile,validate_binding
from .dataset_layout_v1 import digest,read
from .pipeline import write_json
from .cv_failure_diagnostics_v1 import SourcePathsIncomplete,CODE,source_diagnostics
from .continued_source_inputs_v1 import continued_sources
from .continued_curve_extract_v1 import continued_extractors
from .whole_interval_domain_v1 import whole_interval_domain
from .whole_role_receivers_v1 import whole_role_receivers
from .whole_packet_consumers_v1 import whole_packet_consumers
from .whole_head_refinement_v1 import whole_head_refinement
from .cv_completeness_audit_v1 import cv_completeness_audit
from .whole_width_heads_v1 import whole_width_heads
from .whole_head_context_v1 import whole_head_context


@contextmanager
def candidate_scopes(request,folder):
    # All aliases are installed in the same order as the qualified fresh CV.
    with ExitStack() as stack:
        for scope in (continued_sources(request,folder),source_diagnostics(request,folder),continued_extractors(),
            whole_interval_domain(request,folder),whole_role_receivers(request,folder),whole_packet_consumers(request,folder),
            whole_head_refinement(request,folder),cv_completeness_audit(request,folder),whole_width_heads(request,folder),
            whole_head_context(request,folder)):
            stack.enter_context(scope)
        yield


def rebind_report(output,report,binding):
    """Preserve core provenance but never label changed CV as the old profile."""
    output=Path(output)
    core=report['processing_profile']
    if core!=binding['core_binding']:raise ValueError('Completed ancestry differs from candidate binding')
    for page in report['pages']:
        if page.get('experimental_cv',{}).get('search_complete') is not True:
            diagnostic=dict(code=CODE,stage='whole_profile',reason='missing_complete_raster_CV',
                intake_succeeded=True,conversion_completed=False)
            raise SourcePathsIncomplete(diagnostic)
    report['processing_profile']=binding
    report['dch_candidate']=dict(version='1.0',core_sha256=core['sha256'],CV_changed=True,OCR_changed=False,
        CAD_export_changed=False,original_source_sha256=report['source_sha256'],quality_admitted=False,Web_updated=False)
    report['parameters']['profile_version']='dch/1.0'
    report['processing_execution']['interface_contract']='CLI_and_worker_share_DCH_candidate/1.0'
    from .search_completeness_v1 import validate
    for page in report['pages']:
        value=page.get('search_completeness')
        if value is not None:
            value['profile_sha256']=binding['sha256']
            validate(value,report,page)
            write_json(output/page['artifacts']['search_completeness'],value)
        write_json(output/f"page-{page['page_index']+1:03d}-report.json",page)
    write_json(output/'profile-contract.json',binding)
    write_json(output/'report.json',report)
    write_json(output/'profile-artifacts.json',dict(schema_version='profile-artifacts/dch/1.0',
        profile_sha256=binding['sha256'],source_sha256=report['source_sha256'],
        files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size) for p in sorted(output.iterdir())
            if p.is_file() and p.name!='profile-artifacts.json' and p.suffix in ('.json','.png','.dxf')]))
    return report


def run_profile(source,output,options,*,models=None,expected_binding=None,identity=None):
    options=ProcessingOptions.model_validate(options)
    binding=validate_binding(options.profile,expected_binding) if expected_binding else resolve_profile(options.profile)
    output=Path(output).resolve()
    request=dict(input_sha256=digest(Path(source)),_worker_identity=identity or {})
    with candidate_scopes(request,output.parent):
        report=base.run_profile(source,output,options.model_dump(),models=models,expected_binding=binding['core_binding'])
    if digest(Path(source))!=request['input_sha256']:raise ValueError('Original source changed')
    report=rebind_report(output,report,binding)
    from .profile_pipeline_v1 import validate_result
    validate_result(output,report,binding)
    return report
