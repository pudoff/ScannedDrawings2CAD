"""Sealed dispatch: opt-in C12 envelope or exact retained V33 operation."""
import argparse
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for n in ('src','scripts','artifacts/service-runtime-v1/deps','artifacts/cv-skeleton-runtime-v1/deps'):
    sys.path.insert(0,str(ROOT/n))
from cad_recovery.profile_evidence_bridge_v1 import install
install()
from cad_recovery.child_lifecycle_v1 import child_main
from cad_recovery.web_c12_profile_v1 import NAME,validate_binding
from cad_recovery.web_c12_pipeline_v1 import run_profile
from cad_recovery.sealed_child_v1 import finalize
from cad_recovery.candidate_runtime_binding_v1 import observed
from cad_recovery.dataset_layout_v1 import read
from cad_recovery.pipeline import write_json


def execute(request,progress):
    if request['options']['profile']!=NAME:
        from service_profile_diagnostic_v7 import execute as legacy
        from cad_recovery.profile_evidence_bridge_v1 import finalize as legacy_seal
        legacy(request,progress);legacy_seal(request,progress);return
    with progress.phase('document_conversion'):
        run_profile(request['source'],request['output'],request['options'],models=os.environ.get('CAD_DEMO_OCR_MODELS'),
            expected_binding=request['profile_binding'],identity=request['_worker_identity'])
    finalize(request,progress)
    with progress.phase('runtime_after_seal'):
        binding=validate_binding(NAME,request['profile_binding']);modules=observed(ROOT,binding['code'])
        folder=Path(request['output']).parent;sealed=read(folder/'sealed-result.json')
        write_json(folder/'runtime-after-seal.json',dict(identity=request['_worker_identity'],
            profile_sha256=binding['sha256'],manifest=sealed['manifest'],local_modules=modules))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--request',type=Path,required=True)
    child_main(parser.parse_args().request,execute)
