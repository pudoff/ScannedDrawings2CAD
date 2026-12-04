"""Fresh original-input pipeline with both CV and CAD domain continuation."""
from pathlib import Path
from . import dch_candidate_pipeline_v1 as previous
from .dch_candidate_contract_v2 import resolve_profile,validate_binding,ProcessingOptions
from .dataset_layout_v1 import digest
from .pipeline import write_json
from .whole_cad_domain_v1 import whole_cad_domain
from .whole_weak_curvature_v1 import whole_weak_curvature


def run_profile(source,output,options,*,models=None,expected_binding=None,identity=None):
    options=ProcessingOptions.model_validate(options)
    binding=validate_binding(options.profile,expected_binding) if expected_binding else resolve_profile(options.profile)
    output=Path(output).resolve()
    request=dict(input_sha256=digest(Path(source)),_worker_identity=identity or {})
    with previous.candidate_scopes(request,output.parent),whole_cad_domain(request,output.parent),whole_weak_curvature():
        report=previous.base.run_profile(source,output,options.model_dump(),models=models,expected_binding=binding['core_binding'])
    if digest(Path(source))!=request['input_sha256']:raise ValueError('Original source changed')
    report=previous.rebind_report(output,report,binding)
    report['dch_candidate'].update(version='2.0',CAD_assembly_changed=True)
    report['parameters']['profile_version']='dch/2.0'
    report['processing_execution']['interface_contract']='CLI_and_worker_share_DCH_candidate/2.0'
    write_json(output/'report.json',report)
    write_json(output/'profile-artifacts.json',dict(schema_version='profile-artifacts/dch/2.0',
        profile_sha256=binding['sha256'],source_sha256=report['source_sha256'],files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size)
        for p in sorted(output.iterdir()) if p.is_file() and p.name!='profile-artifacts.json' and p.suffix in ('.json','.png','.dxf')]))
    from .profile_pipeline_v1 import validate_result
    validate_result(output,report,binding)
    return report
