"""Exclusive public API IO around an independently retained exact C12 child."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from .unified_contract_v2 import NAME,DISABLED_ADDITIONS,ProcessingOptions
from .candidate_runtime_binding_v1 import required_paths,environment
from .dataset_layout_v1 import digest,encoded
from .retained_numerical_runtime_v1 import CONFIG,config,cache_relative

ROOT=Path(__file__).resolve().parents[2]
SCHEMA='unified-cad/4.0'
PUBLIC_EXPORTER_SHA256='2c18afcac7f8d0839d6c1b35912142c5276b2dbc2b82501209ae739d09134b88'
GENERATED_ANCHOR='src/cad_recovery/compact_trust_v1.py'
ROOTS=('scripts/run_unified_candidate_v4.py','src/cad_recovery/unified_pipeline_v4.py',
       'src/cad_recovery/unified_contract_v4.py','src/cad_recovery/retained_numerical_runtime_v1.py')


def resolve_profile(name=NAME):
    if name!=NAME:raise ValueError('Selected unified profile required')
    retained=config(ROOT);ancestor=retained['bindings']['default'];c12=retained['bindings']['c12']
    if digest(ROOT/'src/cad_recovery/exporter.py')!=PUBLIC_EXPORTER_SHA256:
        raise ValueError('Qualified exclusive-creation public exporter differs')
    if environment()!=c12['runtime_binding']['environment']:
        raise ValueError('Outer runtime environment differs from the retained numerical environment')
    paths=(required_paths(ROOT,ROOTS,{})|{CONFIG})-{GENERATED_ANCHOR}
    code={path:digest(ROOT/path) for path in sorted(paths)}
    body={**deepcopy(ancestor),'name':NAME,'schema_version':SCHEMA,'code':code,
        'definition':{**ancestor['definition'],'unified_revision':'4.0','public_API_IO':'exclusive_creation/1.0'},
        'numerical_base_profile_sha256':c12['sha256'],
        'runtime_binding':{**ancestor['runtime_binding'],'version':'retained-C12-parent/1.0','roots':list(ROOTS)},
        'inherited_qualification_root':cache_relative(ROOT),
        'retained_numerical_runtime':dict(configuration=CONFIG,configuration_sha256=digest(ROOT/CONFIG),
            archive=retained['archive'],original_index_sha256=retained['index']['sha256'],
            original_C12_sha256=c12['sha256'],original_default_sha256=ancestor['sha256'],
            original_compact_sha256=retained['bindings']['compact']['sha256'],
            original_numerical_binding_unchanged=True,source_and_attempt_paths_share_retained_root=True),
        'public_API_IO_guard':dict(version='exclusive_creation/1.0',exporter_sha256=PUBLIC_EXPORTER_SHA256,
            CV_OCR_CAD_algorithms_changed=False,original_scientific_evidence_rebound=False),
        'generated_release_anchor':dict(path=GENERATED_ANCHOR,
            verification='exact_index_and_distribution_trust_SHA_before_execution',
            numerical_code_member=False,reason='generated_index_anchor_cannot_hash_its_own_index'),
        'unified_policy':{**ancestor['unified_policy'],'public_API_existing_outputs_preserved':True,
            'numerical_child_scope':'separately_verified_original_C12_root','numerical_quality_requalified':False}}
    body.pop('sha256',None)
    return {**body,'sha256':sha256(encoded(body)).hexdigest()}


def validate_binding(name,binding):
    expected=resolve_profile(name)
    if expected!=binding:raise ValueError('Retained C12/API IO binding changed')
    return expected
