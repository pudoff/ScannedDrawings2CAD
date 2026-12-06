"""Additional compact-ink profile; the selected C12/default identity is retained."""
from hashlib import sha256
from typing import Literal
from .unified_contract_v2 import ROOT, C12_SHA256, resolve_profile as selected_binding
from .dch_candidate_contract_v12 import ProcessingOptions as C12Options
from .candidate_runtime_binding_v1 import required_paths
from .dataset_layout_v1 import digest, encoded

NAME = 'native_cad_compact_draft'
SCHEMA = 'unified-cad/3.0'
SELECTED_SHA256 = 'b5e9f2402f0209022dbc95fcf31b2ff39a422b1d7899e18030a0ca6fc2add561'
ROOTS = ('scripts/run_unified_candidate_v3.py', 'src/cad_recovery/unified_pipeline_v3.py',
         'src/cad_recovery/unified_contract_v3.py', 'src/cad_recovery/compact_residual_v3.py')


class ProcessingOptions(C12Options):
    profile: Literal['native_cad_compact_draft'] = NAME


def resolve_profile(name=NAME):
    if name != NAME:
        raise ValueError('Compact residual profile required')
    base = selected_binding()
    if base['sha256'] != SELECTED_SHA256 or base['numerical_base_profile_sha256'] != C12_SHA256:
        raise ValueError('The retained selected C12/default ancestor differs')
    paths = required_paths(ROOT, ROOTS, base['code'])
    code = {path:digest(ROOT/path) for path in sorted(paths)}
    if any(code[path] != checksum for path,checksum in base['code'].items()):
        raise ValueError('An immutable ancestor file was changed')
    body = {**base, 'schema_version':SCHEMA, 'name':NAME, 'code':code,
        'definition':{**base['definition'], 'unified_revision':'3.0', 'selected_numerics':'C12_with_exact_compact_residual'},
        'numerical_base_profile_sha256':C12_SHA256, 'selected_default_profile_sha256':base['sha256'],
        'runtime_binding':{**base['runtime_binding'], 'version':'unified-local-import-closure/3.0', 'roots':list(ROOTS)},
        'unified_policy':{**base['unified_policy'], 'supplemental_strategy':'exact_residual_representation_only',
            'compact_residual':dict(version=3, foreground_connectivity=4, background_connectivity=8,
                one_HATCH_per_component=True, source_archive='separate_diagnostic_DXF',
                exact_working_cell_mask_required=True, native_tags_blocks_unchanged_required=True,
                max_vertices_per_page=1000000, max_working_DXF_bytes=2147483648),
            'public_CAD_and_preview_bytes_equal_C12':False, 'recognition_gain':False,
            'default_profile_changed':False, 'selection_basis':'stage4_2.4_14_sources_15_pages_native_all_areas'}}
    body.pop('sha256',None)
    return {**body, 'sha256':sha256(encoded(body)).hexdigest()}


def validate_binding(name,binding):
    expected=resolve_profile(name)
    if expected!=binding:
        raise ValueError('Compact residual source or environment changed')
    return expected
