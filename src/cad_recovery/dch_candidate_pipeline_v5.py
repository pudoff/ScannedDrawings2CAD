"""C4 full original-input phases plus complete arrow seeds and axis receiver."""
from pathlib import Path
from unittest.mock import patch
from . import dch_candidate_pipeline_v4 as previous
from .dch_candidate_contract_v5 import resolve_profile,validate_binding
from .whole_arrow_seed_v1 import whole_arrow_seed
from .whole_axis_domain_v1 import whole_axis_domain
from .dataset_layout_v1 import digest
from .pipeline import write_json


def run_profile(source,output,options,*,models=None,expected_binding=None,identity=None):
    request=dict(input_sha256=digest(Path(source)),_worker_identity=identity or {})
    with (whole_arrow_seed(request,Path(output).parent),whole_axis_domain(),
            patch.object(previous,'resolve_profile',resolve_profile),patch.object(previous,'validate_binding',validate_binding)):
        report=previous.run_profile(source,output,options,models=models,expected_binding=expected_binding,identity=identity)
    report['dch_candidate'].update(version='5.0',arrow_seed_changed=True,axis_receiver_changed=True)
    report['parameters']['profile_version']='dch/5.0'
    report['processing_execution']['interface_contract']='CLI_and_worker_share_DCH_candidate/5.0'
    output=Path(output)
    write_json(output/'report.json',report)
    write_json(output/'profile-artifacts.json',dict(schema_version='profile-artifacts/dch/5.0',
        profile_sha256=report['processing_profile']['sha256'],source_sha256=report['source_sha256'],
        files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size) for p in sorted(output.iterdir())
            if p.is_file() and p.name!='profile-artifacts.json' and p.suffix in ('.json','.png','.dxf')]))
    return report
