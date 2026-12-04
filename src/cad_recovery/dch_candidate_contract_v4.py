"""Separate identity for source-owned table/PART conflict abstention."""
import hashlib
from . import dch_candidate_contract_v3 as previous
from . import profile_evidence_bridge_v1 as base
from .dataset_layout_v1 import read,checked,encoded,digest

ROOT=previous.ROOT
REGISTRY=ROOT/'configs/dch-candidate-runtime-v4.json'
REQUIRED=previous.REQUIRED|{f'src/cad_recovery/{name}.py' for name in (
    'source_owned_table_conflict_v1','whole_table_conflict_v1','dch_candidate_contract_v4','dch_candidate_pipeline_v4')}
REQUIRED=REQUIRED|{'scripts/service_dch_candidate_v4.py'}
CANDIDATE,ProcessingOptions,ProfileError=previous.CANDIDATE,previous.ProcessingOptions,previous.ProfileError


def resolve_profile(name=CANDIDATE):
    if name!=CANDIDATE:raise ProfileError('profile_contract_changed','DCH table conflict candidate required')
    registry=read(REGISTRY)
    if registry.get('schema_version')!='dch-candidate-runtime/4.0' or set(registry['code'])!=REQUIRED or registry.get('production_admitted') is not False:
        raise ProfileError('profile_contract_changed','Incomplete DCH table candidate registry')
    for path,sha in registry['code'].items():checked(ROOT,dict(path=path,sha256=sha))
    base.install();core=base.resolve_profile(name)
    body={**core,'schema_version':'processing-profile/dch/4.0','core_binding':core,
        'definition':{**core['definition'],'dch_candidate_revision':'4.0'},
        'code':{**core['code'],**registry['code'],'configs/dch-candidate-runtime-v4.json':digest(REGISTRY)},
        'CV_OCR_CAD_changed':dict(CV=True,OCR=False,CAD=True),
        'dch_continuation':dict(version='4.0',table_conflict='source_owned_unreviewed_PART_abstention',
            production_admitted=False,quality_admitted=False),'dch_registry_sha256':digest(REGISTRY)}
    body.pop('sha256',None)
    return {**body,'sha256':hashlib.sha256(encoded(body)).hexdigest()}


def validate_binding(name,binding):
    expected=resolve_profile(name)
    if expected!=binding:raise ProfileError('profile_contract_changed','DCH table candidate binding changed')
    return expected
