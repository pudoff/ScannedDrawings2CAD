"""C5 CV/OCR/CAD with source-preserving PDF normalization and document binding."""
from pathlib import Path
from unittest.mock import patch
from . import dch_candidate_pipeline_v5 as previous
from .dch_candidate_contract_v6 import resolve_profile,validate_binding
from .lossless_pdf_input_v1 import normalize
from .pdf_document_binding_v1 import rebind
from .dataset_layout_v1 import digest
from .pipeline import write_json


def run_profile(source,output,options,*,models=None,expected_binding=None,identity=None):
    source=Path(source).resolve();output=Path(output).resolve();analysis=source;proof=None
    if source.suffix.lower()=='.pdf':analysis,proof=normalize(source,output.parent/'pdf-normalization')
    with patch.object(previous,'resolve_profile',resolve_profile),patch.object(previous,'validate_binding',validate_binding):
        report=previous.run_profile(analysis,output,options,models=models,expected_binding=expected_binding,identity=identity)
    if proof:report=rebind(output,report,source,proof)
    report['dch_candidate'].update(version='6.0',pdf_normalization=bool(proof),CV_OCR_CAD_kernels_changed_from_C5=False)
    report['parameters']['profile_version']='dch/6.0'
    report['processing_execution'].update(interface_contract='CLI_and_worker_share_DCH_candidate/6.0',source_name=source.name)
    write_json(output/'report.json',report)
    write_json(output/'profile-artifacts.json',dict(schema_version='profile-artifacts/dch/6.0',
        profile_sha256=report['processing_profile']['sha256'],source_sha256=report['source_sha256'],
        files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size) for p in sorted(output.iterdir())
            if p.is_file() and p.name!='profile-artifacts.json' and p.suffix in ('.json','.png','.dxf')]))
    return report
