"""C7 with geometric evidence read separately from unresolved axis ownership."""
from pathlib import Path
from unittest.mock import patch
from . import dch_candidate_pipeline_v7 as previous
from .dch_candidate_contract_v8 import resolve_profile,validate_binding
from .whole_shared_role_cycle_v1 import whole_shared_role_cycle
from .dataset_layout_v1 import digest
from .pipeline import write_json


def run_profile(source,output,options,*,models=None,expected_binding=None,identity=None):
    with (whole_shared_role_cycle(),patch.object(previous,'resolve_profile',resolve_profile),
            patch.object(previous,'validate_binding',validate_binding)):
        report=previous.run_profile(source,output,options,models=models,expected_binding=expected_binding,identity=identity)
    report['dch_candidate'].update(version='8.0',read_only_automatic_role_ownership=True,semantic_layer_gain_claimed=False)
    report['parameters']['profile_version']='dch/8.0'
    report['processing_execution']['interface_contract']='CLI_and_worker_share_DCH_candidate/8.0'
    output=Path(output)
    write_json(output/'report.json',report)
    write_json(output/'profile-artifacts.json',dict(schema_version='profile-artifacts/dch/8.0',
        profile_sha256=report['processing_profile']['sha256'],source_sha256=report['source_sha256'],
        files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size) for p in sorted(output.iterdir())
            if p.is_file() and p.name!='profile-artifacts.json' and p.suffix in ('.json','.png','.dxf')]))
    return report
