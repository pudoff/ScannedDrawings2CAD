"""Opt-in Web name for the qualified C12 numerical pipeline; legacy stays exact."""
import hashlib
from typing import Literal
from . import profile_contract_v9 as legacy
from . import dch_candidate_contract_v12 as numerical
from .candidate_runtime_binding_v1 import verify
from .dataset_layout_v1 import read,digest,encoded,checked

ROOT=numerical.ROOT
NAME='native_cad_c12_experimental'
LABEL='CAD · круги и размеры (эксперимент)'
PDF_LIMIT=512*1024**2
REGISTRY=ROOT/'configs/web-c12-runtime-v1.json'
ROOTS=('src/cad_recovery/web_c12_profile_v1.py','src/cad_recovery/web_c12_pipeline_v1.py',
    'src/cad_recovery/web_c12_upload_v1.py','src/cad_recovery/web_c12_assets_v1.py',
    'src/cad_recovery/service_web_c12_v1/api.py','src/cad_recovery/service_web_c12_v1/queue.py',
    'src/cad_recovery/service_web_c12_v1/worker.py','scripts/service_profile_web_c12_v1.py',
    'scripts/run_profiles_v34.py','scripts/start_profiles_v34.py')
ProfileError=legacy.ProfileError


def asset_paths():
    base=ROOT/'src/cad_recovery'
    folders=[p for p in base.iterdir() if p.is_dir() and 'assets' in p.name]
    folders += [p/'assets' for p in base.iterdir() if p.is_dir() and (p/'assets').is_dir()]
    return sorted({p.relative_to(ROOT).as_posix() for folder in folders for p in folder.rglob('*') if p.is_file()})


def envelope_inputs(original):
    return {**original['code'],**{p:digest(ROOT/p) for p in asset_paths()}}


class ProcessingOptions(legacy.ProcessingOptions):
    profile:Literal['baseline','geometry_observations','presentation_draft','native_observations',
        'experimental_draft','native_cad_draft','native_cad_review_demo','native_cad_layers_draft',
        'native_cad_c12_experimental']=legacy.NATIVE


def resolve_profile(name=NAME):
    if name!=NAME:return legacy.resolve_profile(name)
    original=numerical.resolve_profile()
    registry=read(REGISTRY)
    if (registry.get('schema_version')!='web-c12-runtime/1.0'
            or registry.get('numerical_profile_sha256')!=original['sha256']
            or registry.get('production_admitted') is not False):
        raise ProfileError('profile_contract_changed','Web C12 registry differs')
    verify(ROOT,registry,numerical_code=envelope_inputs(original),roots=ROOTS)
    qualification=read(checked(ROOT,registry['qualification']))
    if qualification['decision']!='C12_RUNTIME_FORMAT_GO_CAD_HTTP_REQUIRED':
        raise ProfileError('profile_contract_changed','C12 qualification differs')
    body={**original,'schema_version':'processing-profile/web-c12/1.0','name':NAME,
        'definition':{**original['definition'],'revision':'web-c12/1.0','label':LABEL,
            'export':'C12_whole_primitives_and_paired_DIMENSION_draft',
            'pdf_upload_max_bytes':PDF_LIMIT,'manual_CAD_verified':False},
        'numerical_profile_sha256':original['sha256'],
        'upload_limits':dict(pdf_bytes=PDF_LIMIT,raster_bytes=50*1024**2,legacy_profiles_bytes=50*1024**2),
        'runtime_binding':{**original['runtime_binding'],'version':'web-c12-envelope/1.0',
            'roots':list(ROOTS),'environment':registry['environment']},
        'code':{**registry['code'],'configs/web-c12-runtime-v1.json':digest(REGISTRY),
            registry['qualification']['path']:registry['qualification']['sha256']},
        'web_c12_qualification':registry['qualification'],
        'web_c12_runtime_registry_sha256':digest(REGISTRY),
        'web_execution_envelope':dict(version='1.0',numerical_algorithms_changed=False,
            legacy_default_unchanged=True,PDF_upload_max_bytes=PDF_LIMIT,
            PNG_JPEG_upload_max_bytes=50*1024**2,manual_CAD_verified=False,production_admitted=False)}
    body.pop('sha256',None)
    return {**body,'sha256':hashlib.sha256(encoded(body)).hexdigest()}


def validate_binding(name,value):
    if name!=NAME:return legacy.validate_binding(name,value)
    expected=resolve_profile(name)
    if value!=expected:raise ProfileError('profile_contract_changed','Queued Web C12 binding differs')
    return expected
