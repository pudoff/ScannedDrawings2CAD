"""The qualified V2 candidate with complete source-owned glyph contexts."""
from pathlib import Path
from unittest.mock import patch
from . import dch_candidate_pipeline_v2 as previous
from .dch_candidate_contract_v3 import resolve_profile,validate_binding
from .whole_glyph_context_v1 import whole_glyph_context
from .dataset_layout_v1 import digest
from .pipeline import write_json


def run_profile(source,output,options,*,models=None,expected_binding=None,identity=None):
    # V2 owns the same isolated phases and numerical CV/CAD implementations.
    with whole_glyph_context(),patch.object(previous,'resolve_profile',resolve_profile),patch.object(previous,'validate_binding',validate_binding):
        report=previous.run_profile(source,output,options,models=models,expected_binding=expected_binding,identity=identity)
    report['dch_candidate'].update(version='3.0',glyph_context_changed=True)
    report['parameters']['profile_version']='dch/3.0'
    report['processing_execution']['interface_contract']='CLI_and_worker_share_DCH_candidate/3.0'
    output=Path(output)
    write_json(output/'report.json',report)
    write_json(output/'profile-artifacts.json',dict(schema_version='profile-artifacts/dch/3.0',
        profile_sha256=report['processing_profile']['sha256'],source_sha256=report['source_sha256'],
        files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size) for p in sorted(output.iterdir())
            if p.is_file() and p.name!='profile-artifacts.json' and p.suffix in ('.json','.png','.dxf')]))
    return report
