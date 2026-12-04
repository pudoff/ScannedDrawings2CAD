"""C12 inside a signed Web execution envelope; no numerical changes or caches."""
from pathlib import Path
from unittest.mock import patch
from . import dch_candidate_pipeline_v12 as numerical
from .dch_candidate_contract_v12 import resolve_profile as numerical_binding,CANDIDATE
from .web_c12_profile_v1 import ROOT,NAME,ProcessingOptions,resolve_profile,validate_binding
from .candidate_runtime_binding_v1 import observed
from .dataset_layout_v1 import digest,read
from .pipeline import write_json


def run_profile(source,output,options,*,models=None,expected_binding=None,identity=None):
    options=ProcessingOptions.model_validate(options)
    if options.profile!=NAME:raise ValueError('Web C12 opt-in profile required')
    binding=validate_binding(NAME,expected_binding) if expected_binding else resolve_profile(NAME)
    old=numerical_binding()
    if binding['numerical_profile_sha256']!=old['sha256'] or any(binding['code'].get(p)!=s for p,s in old['code'].items()):
        raise ValueError('Web envelope changed a C12 dependency')
    # C12's source/model guards still run unchanged. Its local import checker
    # validates the explicitly signed superset needed by this Web adapter.
    def envelope_modules(root,unused):return observed(root,binding['code'])
    with patch.object(numerical,'observed',envelope_modules):
        report=numerical.run_profile(source,output,{**options.model_dump(),'profile':CANDIDATE},
            models=models,expected_binding=old,identity=identity)
    output=Path(output).resolve()
    write_json(output/'private/c12-web-envelope-parent-report.json',report)
    prior=read(output/'runtime-binding.json')
    prior['execution_envelope_sha256']=binding['sha256']
    write_json(output/'private/c12-web-envelope-parent-runtime.json',prior)
    report['processing_profile']=binding;report['processing_options']=options.model_dump()
    report['parameters'].update(profile=NAME,profile_version='web-c12/1.0')
    report['processing_execution']['interface_contract']='Web_and_worker_share_C12/1.0'
    report['web_c12_integration']=dict(version='1.0',numerical_profile_sha256=old['sha256'],
        numerical_algorithms_changed=False,experimental=True,manual_CAD_verified=False)
    proof=dict(schema_version='web-c12-observed-runtime/1.0',profile_sha256=binding['sha256'],
        source_sha256=report['source_sha256'],identity=identity or {},numerical_profile_sha256=old['sha256'],
        local_modules=observed(ROOT,binding['code']),environment=binding['runtime_binding']['environment'])
    write_json(output/'runtime-binding.json',proof)
    report['runtime_binding_verification']=dict(report='runtime-binding.json',sha256=digest(output/'runtime-binding.json'),
        observed_local_modules=len(proof['local_modules']),local_closure_verified=True)
    from .search_completeness_v1 import validate
    for page in report['pages']:
        coverage=page.get('search_completeness')
        if coverage is not None:
            coverage['profile_sha256']=binding['sha256'];validate(coverage,report,page)
            write_json(output/page['artifacts']['search_completeness'],coverage)
        write_json(output/f"page-{page['page_index']+1:03d}-report.json",page)
    write_json(output/'profile-contract.json',binding);write_json(output/'report.json',report)
    write_json(output/'profile-artifacts.json',dict(schema_version='profile-artifacts/web-c12/1.0',
        profile_sha256=binding['sha256'],source_sha256=report['source_sha256'],files=[
            dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size) for p in sorted(output.iterdir())
            if p.is_file() and p.name!='profile-artifacts.json' and p.suffix in ('.json','.png','.dxf')]))
    numerical.numerical.validate_public(output,report,binding)
    validate_binding(NAME,binding)
    return report
