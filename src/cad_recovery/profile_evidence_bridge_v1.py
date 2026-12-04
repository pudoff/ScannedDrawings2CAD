"""Explicit profile10: verify archived qualification code without losing newer work.

Installed only by the new launcher/children. Profile9 and all old source files
remain unchanged on disk. This alias never applies to a computational module.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path

from . import profile_contract_v3 as legacy
from . import profile_contract_v9 as contract
from . import profile_pipeline_v9 as pipeline
from .dataset_layout_v1 import checked,digest,encoded,read
from .pipeline import write_json

ROOT=Path(__file__).resolve().parents[2]
REGISTRY=ROOT/'configs/web-evidence-alias-v1.json'
ORIGINAL=dict(path='scripts/prepare_contact_role_controls_v1.py',
              sha256='46bd466418bbd0b7221565b292c4483c1e7767711ea58f3f898cf57dec52043d')
ARCHIVE='artifacts/web-evidence-alias-v1/prepare_contact_role_controls_v1.py'
OLD_RESOLVE=contract.resolve_profile
OLD_VALIDATE=contract.validate_binding
OLD_RUN=pipeline.run_profile
OLD_CHECKED=legacy.checked
INSTALLED=False


def policy():
    value=read(REGISTRY)
    if (value['schema_version']!='web-evidence-alias/1.0'or value['original']!=ORIGINAL
        or value['archive']!=dict(path=ARCHIVE,sha256=ORIGINAL['sha256'])or value['CV_OCR_CAD_changed']is not False):
        raise ValueError('Only the exact historical qualification-script alias is allowed')
    checked(ROOT,value['archive'])
    return value


def evidence_checked(root,record):
    if Path(root).resolve()==ROOT and record==ORIGINAL:
        return checked(ROOT,policy()['archive'])
    return OLD_CHECKED(root,record)


def resolve_profile(name):
    value=policy();core=OLD_RESOLVE(name)
    code={k:v for k,v in core['code'].items()if k!=ORIGINAL['path']}
    code.update({ARCHIVE:ORIGINAL['sha256'],
                 'src/cad_recovery/profile_evidence_bridge_v1.py':digest(Path(__file__)),
                 'configs/web-evidence-alias-v1.json':digest(REGISTRY)})
    body={**core,'schema_version':'processing-profile/10.0','core_binding':core,'code':code,
          'qualification_evidence_alias':value,'evidence_alias_registry_sha256':digest(REGISTRY),
          'CV_OCR_CAD_changed':False}
    body.pop('sha256',None)
    return {**body,'sha256':hashlib.sha256(encoded(body)).hexdigest()}


def validate_binding(name,value):
    if value and value.get('schema_version')!='processing-profile/10.0':
        with original_contract():return OLD_VALIDATE(name,value)
    expected=resolve_profile(name)
    if expected!=value:raise contract.ProfileError('profile_contract_changed','Archived-evidence profile binding changed')
    return expected


@contextmanager
def original_contract():
    """Used only in the single-conversion child, never while serving requests."""
    before=(contract.resolve_profile,contract.validate_binding)
    contract.resolve_profile,contract.validate_binding=OLD_RESOLVE,OLD_VALIDATE
    try:yield
    finally:contract.resolve_profile,contract.validate_binding=before


def run_profile(source,output,options,*,models=None,expected_binding=None):
    name=contract.ProcessingOptions.model_validate(options).profile
    if expected_binding and expected_binding.get('schema_version')!='processing-profile/10.0':
        with original_contract():return OLD_RUN(source,output,options,models=models,expected_binding=expected_binding)
    binding=validate_binding(name,expected_binding)if expected_binding else resolve_profile(name)
    with original_contract():
        result=OLD_RUN(source,output,options,models=models,expected_binding=binding['core_binding'])
    out=Path(output)
    if result['processing_profile']!=binding['core_binding']:raise ValueError('Core changed during archived-evidence conversion')
    result['processing_profile']=binding
    result['processing_execution']['interface_contract']='CLI_and_worker_share_run_profile/10.0'
    result['parameters']['profile_version']='10.0'
    result['qualification_evidence_alias']=binding['qualification_evidence_alias']
    from .search_completeness_v1 import validate
    for page in result['pages']:
        value=page.get('search_completeness')
        if value is not None:
            value['profile_sha256']=binding['sha256']
            validate(value,result,page)
            write_json(out/f"page-{page['page_index']+1:03d}-search-completeness.json",value)
            write_json(out/f"page-{page['page_index']+1:03d}-report.json",page)
    write_json(out/'profile-contract.json',binding);write_json(out/'report.json',result)
    write_json(out/'profile-artifacts.json',dict(schema_version='profile-artifacts/10.0',
        profile_sha256=binding['sha256'],source_sha256=result['source_sha256'],
        qualification_evidence_alias=binding['qualification_evidence_alias'],
        files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size)
               for p in sorted(out.iterdir())if p.is_file()and p.name!='profile-artifacts.json'and p.suffix in('.json','.png','.dxf')]))
    return result


def finalize(request,progress,*,seal=None):
    from . import sealed_child_v1,sealed_child_v2
    if request.get('profile_binding',{}).get('schema_version')!='processing-profile/10.0':
        return sealed_child_v2.finalize(request,progress,seal=seal)
    from .runtime_io_v1 import read_json
    from .service_profiles_v9.storage import Storage
    from types import SimpleNamespace
    def enriched(folder,summary):
        report=read_json(Path(folder)/'output/report.json',limit=16*1024*1024)
        sealed_child_v2.add_coverage(summary,report,Path(folder)/'output')
        files=Storage(SimpleNamespace(root=Path(request['_artifact_storage'])))
        return (seal or files.seal)(folder,summary)
    return sealed_child_v1.finalize(request,progress,seal=enriched)


def install():
    global INSTALLED
    if INSTALLED:return
    policy()
    legacy.checked=evidence_checked
    contract.resolve_profile=resolve_profile;contract.validate_binding=validate_binding
    pipeline.run_profile=run_profile
    from . import sealed_child_v3
    sealed_child_v3.finalize=finalize
    INSTALLED=True
