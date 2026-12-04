"""Bind the complete CAD domain and weak-family continuation separately."""
import hashlib
from . import dch_candidate_contract_v1 as previous
from .dataset_layout_v1 import read,checked,encoded,digest

ROOT=previous.ROOT
REGISTRY=ROOT/'configs/dch-candidate-runtime-v2.json'
REQUIRED=previous.REQUIRED|{f'src/cad_recovery/{name}.py' for name in (
    'whole_cad_domain_v1','continued_weak_curvature_fitter_v1','whole_weak_curvature_v1',
    'dch_candidate_contract_v2','dch_candidate_pipeline_v2')}|{'scripts/service_dch_candidate_v2.py'}
CANDIDATE,ProcessingOptions,ProfileError=previous.CANDIDATE,previous.ProcessingOptions,previous.ProfileError


def resolve_profile(name=CANDIDATE):
    if name!=CANDIDATE:raise ProfileError('profile_contract_changed','DCH CAD candidate profile required')
    registry=read(REGISTRY)
    if registry.get('schema_version')!='dch-candidate-runtime/2.0' or set(registry['code'])!=REQUIRED or registry.get('production_admitted') is not False:
        raise ProfileError('profile_contract_changed','Incomplete DCH CAD candidate registry')
    for path,sha in registry['code'].items():checked(ROOT,dict(path=path,sha256=sha))
    previous.base.install();core=previous.base.resolve_profile(name)
    body={**core,'schema_version':'processing-profile/dch/2.0','core_binding':core,
        'definition':{**core['definition'],'dch_candidate_revision':'2.0'},
        'code':{**core['code'],**registry['code'],'configs/dch-candidate-runtime-v2.json':digest(REGISTRY)},
        'CV_OCR_CAD_changed':dict(CV=True,OCR=False,CAD=True),
        'dch_continuation':dict(version='2.0',production_admitted=False,quality_admitted=False),'dch_registry_sha256':digest(REGISTRY)}
    body.pop('sha256',None)
    return {**body,'sha256':hashlib.sha256(encoded(body)).hexdigest()}


def validate_binding(name,binding):
    expected=resolve_profile(name)
    if expected!=binding:raise ProfileError('profile_contract_changed','DCH CAD candidate binding changed')
    return expected
