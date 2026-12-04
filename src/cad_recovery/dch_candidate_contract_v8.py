"""Source-bound C8; original C5-C7 contracts and attempts stay immutable."""
import hashlib
from . import dch_candidate_contract_v7 as previous
from . import profile_evidence_bridge_v1 as base
from .dataset_layout_v1 import read,checked,encoded,digest

ROOT=previous.ROOT
REGISTRY=ROOT/'configs/dch-candidate-runtime-v8.json'
REQUIRED=previous.REQUIRED|{f'src/cad_recovery/{name}.py' for name in (
    'shared_role_cycle_v1','shared_cycle_role_guard_v1','whole_shared_role_cycle_v1',
    'dch_candidate_contract_v8','dch_candidate_pipeline_v8')}
REQUIRED=REQUIRED|{'scripts/service_dch_candidate_v8.py'}
CANDIDATE,ProcessingOptions,ProfileError=previous.CANDIDATE,previous.ProcessingOptions,previous.ProfileError


def resolve_profile(name=CANDIDATE):
    if name!=CANDIDATE:raise ProfileError('profile_contract_changed','Shared source role candidate required')
    registry=read(REGISTRY)
    if registry.get('schema_version')!='dch-candidate-runtime/8.0' or set(registry['code'])!=REQUIRED or registry.get('production_admitted') is not False:
        raise ProfileError('profile_contract_changed','Incomplete shared role registry')
    for path,sha in registry['code'].items():checked(ROOT,dict(path=path,sha256=sha))
    base.install();core=base.resolve_profile(name)
    body={**core,'schema_version':'processing-profile/dch/8.0','core_binding':core,
        'definition':{**core['definition'],'dch_candidate_revision':'8.0'},
        'code':{**core['code'],**registry['code'],'configs/dch-candidate-runtime-v8.json':digest(REGISTRY)},
        'CV_OCR_CAD_changed':dict(CV=True,OCR=False,CAD=True),
        'dch_continuation':dict(version='8.0',source_cycle='read_only_unresolved_axis_owner',
            production_admitted=False,quality_admitted=False),'dch_registry_sha256':digest(REGISTRY)}
    body.pop('sha256',None)
    return {**body,'sha256':hashlib.sha256(encoded(body)).hexdigest()}


def validate_binding(name,binding):
    expected=resolve_profile(name)
    if expected!=binding:raise ProfileError('profile_contract_changed','Shared role binding changed')
    return expected
