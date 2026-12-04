"""C12: complete conservative local worker closure; C11 numerics unchanged."""
import hashlib
from . import dch_candidate_contract_v11 as previous
from .candidate_runtime_binding_v1 import verify
from .dataset_layout_v1 import read, digest, encoded

ROOT=previous.ROOT
REGISTRY=ROOT/'configs/dch-candidate-runtime-v12.json'
ROOTS=('scripts/service_dch_candidate_v12.py', 'src/cad_recovery/dch_candidate_pipeline_v12.py',
    'src/cad_recovery/dch_candidate_contract_v12.py', 'src/cad_recovery/candidate_runtime_binding_v1.py')
CANDIDATE,ProcessingOptions,ProfileError=previous.CANDIDATE,previous.ProcessingOptions,previous.ProfileError


def resolve_profile(name=CANDIDATE):
    original=previous.resolve_profile(name)
    registry=read(REGISTRY)
    if (registry.get('schema_version')!='dch-candidate-runtime/12.0'
            or registry.get('production_admitted') is not False
            or registry.get('numerical_candidate_sha256')!=original['sha256']):
        raise ProfileError('profile_contract_changed','C12 runtime identity differs')
    verify(ROOT,registry,numerical_code=original['code'],roots=ROOTS)
    body={**original,'schema_version':'processing-profile/dch/12.0',
        'numerical_candidate_sha256':original['sha256'],
        'definition':{**original['definition'],'dch_candidate_revision':'12.0'},
        'code':{**registry['code'],'configs/dch-candidate-runtime-v12.json':digest(REGISTRY)},
        'dch_continuation':dict(version='12.0',base='C11',numerical_algorithms_changed=False,
            production_admitted=False,quality_admitted=False),
        'dch_registry_sha256':digest(REGISTRY),
        'runtime_binding':dict(version='local-import-closure/1.0',roots=list(ROOTS),
            environment=registry['environment'],dynamic_local_imports_must_be_bound=True,
            external_native_binary_closure_proven=False)}
    body.pop('sha256',None)
    return {**body,'sha256':hashlib.sha256(encoded(body)).hexdigest()}


def validate_binding(name,binding):
    expected=resolve_profile(name)
    if expected!=binding:
        raise ProfileError('profile_contract_changed','C12 completed binding differs')
    return expected
