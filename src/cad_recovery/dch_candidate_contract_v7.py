"""Fresh binding for observed source cycles; preceding candidates stay frozen."""
import hashlib
from . import dch_candidate_contract_v6 as previous
from . import profile_evidence_bridge_v1 as base
from .dataset_layout_v1 import read,checked,encoded,digest

ROOT=previous.ROOT
REGISTRY=ROOT/'configs/dch-candidate-runtime-v7.json'
REQUIRED=previous.REQUIRED|{f'src/cad_recovery/{name}.py' for name in (
    'source_family_cycle_v1','source_cycle_role_guard_v1','whole_source_family_cycle_v1',
    'dch_candidate_contract_v7','dch_candidate_pipeline_v7')}
REQUIRED=REQUIRED|{'scripts/service_dch_candidate_v7.py'}
CANDIDATE,ProcessingOptions,ProfileError=previous.CANDIDATE,previous.ProcessingOptions,previous.ProfileError


def resolve_profile(name=CANDIDATE):
    if name!=CANDIDATE:raise ProfileError('profile_contract_changed','Source cycle candidate required')
    registry=read(REGISTRY)
    if registry.get('schema_version')!='dch-candidate-runtime/7.0' or set(registry['code'])!=REQUIRED or registry.get('production_admitted') is not False:
        raise ProfileError('profile_contract_changed','Incomplete source cycle registry')
    for path,sha in registry['code'].items():checked(ROOT,dict(path=path,sha256=sha))
    base.install();core=base.resolve_profile(name)
    body={**core,'schema_version':'processing-profile/dch/7.0','core_binding':core,
        'definition':{**core['definition'],'dch_candidate_revision':'7.0'},
        'code':{**core['code'],**registry['code'],'configs/dch-candidate-runtime-v7.json':digest(REGISTRY)},
        'CV_OCR_CAD_changed':dict(CV=True,OCR=False,CAD=True),
        'dch_continuation':dict(version='7.0',source_cycle='unique_observed_closed_family',
            production_admitted=False,quality_admitted=False),'dch_registry_sha256':digest(REGISTRY)}
    body.pop('sha256',None)
    return {**body,'sha256':hashlib.sha256(encoded(body)).hexdigest()}


def validate_binding(name,binding):
    expected=resolve_profile(name)
    if expected!=binding:raise ProfileError('profile_contract_changed','Source cycle binding changed')
    return expected
