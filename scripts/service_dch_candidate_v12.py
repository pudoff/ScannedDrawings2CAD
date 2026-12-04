"""Isolated C12 worker with pre/post-conversion and post-seal local bindings."""
import argparse
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for name in ('src','scripts','artifacts/service-runtime-v1/deps','artifacts/cv-skeleton-runtime-v1/deps'):
    sys.path.insert(0,str(ROOT/name))
from cad_recovery.child_lifecycle_v1 import child_main
from cad_recovery.sealed_child_v1 import finalize
from cad_recovery.dch_candidate_pipeline_v12 import run_profile
from cad_recovery.dch_candidate_contract_v12 import resolve_profile,validate_binding
from cad_recovery.candidate_runtime_binding_v1 import observed
from cad_recovery.dataset_layout_v1 import digest,read
from cad_recovery.pipeline import write_json


def execute(request,progress):
    if digest(Path(request['source']))!=request['input_sha256']:
        raise ValueError('Original source changed')
    with progress.phase('document_conversion'):
        run_profile(request['source'],request['output'],request['options'],models=os.environ.get('CAD_DEMO_OCR_MODELS'),
            expected_binding=request['profile_binding'],identity=request['_worker_identity'])
    finalize(request,progress)
    with progress.phase('runtime_after_seal'):
        binding=validate_binding(request['options']['profile'],request['profile_binding'])
        modules=observed(ROOT,binding['code'])
        folder=Path(request['output']).parent
        sealed=read(folder/'sealed-result.json')
        write_json(folder/'runtime-after-seal.json',dict(schema_version='candidate-runtime-after-seal/1.0',
            identity=request['_worker_identity'],profile_sha256=binding['sha256'],manifest=sealed['manifest'],
            local_modules=modules,local_closure_verified=True,numerical_algorithms_changed=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--request',type=Path);parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        binding=resolve_profile();modules=observed(ROOT,binding['code'])
        print('OK: C12 local closure and versions; '+str(len(modules))+' loaded local modules. No services started.')
    elif args.request:
        child_main(args.request,execute)
    else:
        parser.error('Use --check or --request')
