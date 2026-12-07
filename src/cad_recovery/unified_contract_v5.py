"""Qualified residual compaction around the retained C12/API IO boundary."""
from copy import deepcopy
from hashlib import sha256
from typing import Literal
from .unified_contract_v4 import ROOT,GENERATED_ANCHOR,resolve_profile as selected_binding
from .unified_contract_v3 import NAME
from .dch_candidate_contract_v12 import ProcessingOptions as C12Options
from .candidate_runtime_binding_v1 import required_paths
from .dataset_layout_v1 import digest,encoded
from .retained_numerical_runtime_v1 import config

SCHEMA='unified-cad/5.0'
ROOTS=('scripts/run_unified_candidate_v5.py','src/cad_recovery/unified_pipeline_v5.py',
       'src/cad_recovery/unified_contract_v5.py','src/cad_recovery/compact_residual_v3.py')


class ProcessingOptions(C12Options):
    profile:Literal['native_cad_compact_draft']=NAME


def resolve_profile(name=NAME):
    if name!=NAME:raise ValueError('Compact residual profile required')
    base=selected_binding();retained=config(ROOT);ancestor=retained['bindings']['compact']
    original={r['path']:r['sha256'] for r in retained['files']}
    if digest(ROOT/'src/cad_recovery/compact_residual_v3.py')!=original['src/cad_recovery/compact_residual_v3.py']:
        raise ValueError('Qualified residual compactor changed')
    paths=required_paths(ROOT,ROOTS,base['code'])-{GENERATED_ANCHOR};code={path:digest(ROOT/path) for path in sorted(paths)}
    if any(code[path]!=checksum for path,checksum in base['code'].items()):raise ValueError('Selected IO parent changed')
    body={**deepcopy(base),'schema_version':SCHEMA,'name':NAME,'code':code,
        'definition':{**ancestor['definition'],'unified_revision':'5.0','public_API_IO':'exclusive_creation/1.0'},
        'selected_default_profile_sha256':base['sha256'],
        'runtime_binding':{**base['runtime_binding'],'roots':list(ROOTS)},
        'unified_policy':{**ancestor['unified_policy'],'public_API_existing_outputs_preserved':True,
            'default_profile_changed':True,'default_profile_name_changed':False,
            'default_numerical_algorithms_changed':False,
            'numerical_child_scope':'separately_verified_original_C12_root','numerical_quality_requalified':False}}
    body.pop('sha256',None)
    return {**body,'sha256':sha256(encoded(body)).hexdigest()}


def validate_binding(name,binding):
    expected=resolve_profile(name)
    if expected!=binding:raise ValueError('Compact retained C12/API IO binding changed')
    return expected
