"""C11 conversion under a complete local-runtime envelope, no fit/OCR changes."""
from pathlib import Path
import time
from . import dch_candidate_pipeline_v11 as numerical
from .dch_candidate_contract_v11 import resolve_profile as numerical_binding
from .dch_candidate_contract_v12 import ROOT, ProcessingOptions, resolve_profile, validate_binding
from .candidate_runtime_binding_v1 import observed
from .dataset_layout_v1 import digest
from .pipeline import write_json


def run_profile(source, output, options, *, models=None, expected_binding=None, identity=None):
    tick=time.perf_counter()
    options=ProcessingOptions.model_validate(options)
    binding=validate_binding(options.profile,expected_binding) if expected_binding else resolve_profile(options.profile)
    old=numerical_binding(options.profile)
    if old['sha256']!=binding['numerical_candidate_sha256']:
        raise ValueError('C11 numerical identity differs')
    report=numerical.run_profile(source,output,options.model_dump(),models=models,
        expected_binding=old,identity=identity)
    output=Path(output).resolve()
    write_json(output/'private/c11-numerical-report.json',report)
    report['processing_profile']=binding
    report['dch_candidate'].update(version='12.0',numerical_candidate_sha256=old['sha256'],
        numerical_algorithms_changed_from_C11=False,Web_updated=False)
    report['parameters']['profile_version']='dch/12.0'
    report['processing_execution'].update(interface_contract='CLI_and_worker_share_DCH_candidate/12.0',
        elapsed_seconds=time.perf_counter()-tick)
    report['elapsed_seconds']=time.perf_counter()-tick
    proof=dict(schema_version='candidate-runtime-observed/1.0',profile_sha256=binding['sha256'],
        source_sha256=report['source_sha256'],identity=identity or {},
        numerical_candidate_sha256=old['sha256'],local_modules=observed(ROOT,binding['code']),
        environment=binding['runtime_binding']['environment'],numerical_algorithms_changed=False,
        external_native_binary_closure_proven=False,Web_updated=False)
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
    write_json(output/'profile-contract.json',binding)
    write_json(output/'report.json',report)
    write_json(output/'profile-artifacts.json',dict(schema_version='profile-artifacts/dch/12.0',
        profile_sha256=binding['sha256'],source_sha256=report['source_sha256'],
        files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size)
            for p in sorted(output.iterdir()) if p.is_file() and p.name!='profile-artifacts.json'
            and p.suffix in ('.json','.png','.dxf')]))
    numerical.validate_public(output,report,binding)
    validate_binding(options.profile,binding)
    return report
