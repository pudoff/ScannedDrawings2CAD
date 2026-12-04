"""Explicit candidate identity over an unchanged, verified Web ancestry."""
import hashlib
from pathlib import Path
from . import profile_evidence_bridge_v1 as base
from .profile_contract_v9 import ProcessingOptions, CANDIDATE, ProfileError
from .dataset_layout_v1 import checked,read,encoded,digest

ROOT=Path(__file__).resolve().parents[2]
REGISTRY=ROOT/'configs/dch-candidate-runtime-v1.json'
RUNTIME_FILES=(
    'resumable_source_paths_v1','continued_source_inputs_v1','continued_curve_extract_v1',
    'continued_interval_roles_v1','continued_interval_support_v1','continued_boundary_walk_v1',
    'whole_interval_domain_v1','cv_failure_diagnostics_v1','role_packet_domain_v1',
    'continued_source_chain_routes_v1','continued_local_chain_v1','continued_local_chain_v2',
    'continued_local_guard_v1','continued_local_guard_v2','continued_boundary_overlay_v1',
    'continued_supported_overlay_v1','whole_role_receivers_v1','continued_head_junction_v1',
    'continued_open_reference_chains_v1','continued_open_reference_context_v1',
    'continued_grid_role_revision_v1','continued_source_region_roles_v1','continued_part_admission_v1',
    'continued_frame_grid_guard_v1','whole_packet_consumers_v1','continued_head_refinement_v1',
    'whole_head_refinement_v1','cv_completeness_audit_v1','continued_local_width_heads_v1',
    'whole_width_heads_v1','continued_text_components_v1','continued_head_source_context_v1',
    'continued_curved_source_heads_v1','whole_head_context_v1','dch_candidate_contract_v1','dch_candidate_pipeline_v1')
REQUIRED={f'src/cad_recovery/{name}.py' for name in RUNTIME_FILES}|{'scripts/service_dch_candidate_v1.py'}


def resolve_profile(name=CANDIDATE):
    if name!=CANDIDATE:raise ProfileError('profile_contract_changed','DCH candidate supports the raster CAD/layer profile only')
    registry=read(REGISTRY)
    if (registry.get('schema_version')!='dch-candidate-runtime/1.0' or set(registry['code'])!=REQUIRED
        or registry.get('production_admitted') is not False):
        raise ProfileError('profile_contract_changed','Incomplete DCH candidate registry')
    for path,sha in registry['code'].items():checked(ROOT,dict(path=path,sha256=sha))
    base.install()
    core=base.resolve_profile(name)
    body={**core,'schema_version':'processing-profile/dch/1.0','core_binding':core,
        'definition':{**core['definition'],'dch_candidate_revision':'1.0'},
        'code':{**core['code'],**registry['code'],'configs/dch-candidate-runtime-v1.json':digest(REGISTRY)},
        'CV_OCR_CAD_changed':dict(CV=True,OCR=False,CAD=False),
        'dch_continuation':dict(version='1.0',production_admitted=False,quality_admitted=False),
        'dch_registry_sha256':digest(REGISTRY)}
    body.pop('sha256',None)
    return {**body,'sha256':hashlib.sha256(encoded(body)).hexdigest()}


def validate_binding(name,binding):
    expected=resolve_profile(name)
    if binding!=expected:raise ProfileError('profile_contract_changed','DCH candidate binding changed')
    return expected
