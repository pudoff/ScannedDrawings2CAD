"""M6-selected numerical route: exact C12; rejected additions stay disabled."""
from hashlib import sha256
from pathlib import Path
from typing import Literal

from .dch_candidate_contract_v12 import ProcessingOptions as C12Options, resolve_profile as c12_binding
from .candidate_runtime_binding_v1 import required_paths
from .dataset_layout_v1 import digest, encoded

ROOT = Path(__file__).resolve().parents[2]
NAME = 'native_cad_unified_draft'
SCHEMA = 'unified-cad/2.0'
C12_SHA256 = '64ca4253c42ebcac4231ea08d3ecec35306c0b493a98a9a3d459fdb1355201a2'
ROOTS = ('scripts/run_unified_candidate_v2.py', 'src/cad_recovery/unified_pipeline_v2.py', 'src/cad_recovery/unified_contract_v2.py',
         'scripts/service_dch_candidate_v12.py')
DISABLED_ADDITIONS = {'arc_join': False, 'dimension_recovery': False,
                      'supplemental_local_ocr': False, 'diameter_shelves': False}


class ProcessingOptions(C12Options):
    profile: Literal['native_cad_unified_draft'] = NAME


def resolve_profile(name=NAME):
    if name != NAME:
        raise ValueError('Selected unified numerical profile required')
    base = c12_binding()
    if base['sha256'] != C12_SHA256:
        raise ValueError('The selected exact C12 ancestor differs')
    paths = required_paths(ROOT, ROOTS, base['code'])
    code = {path: digest(ROOT/path) for path in sorted(paths)}
    if any(code[path] != checksum for path, checksum in base['code'].items()):
        raise ValueError('The numerical C12 ancestor was changed')
    body = {**base, 'schema_version': SCHEMA, 'name': NAME, 'code': code,
        'definition': {**base['definition'], 'unified_revision': '2.0', 'selected_numerics': 'exact_C12'},
        'numerical_base_profile_sha256': base['sha256'],
        'runtime_binding': dict(version='unified-local-import-closure/2.0', roots=list(ROOTS),
            environment=base['runtime_binding']['environment'], dynamic_local_imports_must_be_bound=True,
            external_native_binary_closure_proven=False),
        'unified_policy': dict(base_conversions=1, base_strategy='isolated_exact_C12_child',
            supplemental_strategy='disabled_after_M6', additions=dict(DISABLED_ADDITIONS),
            selection_basis='M6_14_inputs_15_pages_2026-12-05',
            arc_decision='NO_GO_boundary_regression_D02_6C61',
            annotation_decision='HOLD_no_admitted_dimension_gain',
            public_CAD_and_preview_bytes_equal_C12=True, source_CAD_used_in_inference=False,
            training_performed=False, physical_units_confirmed=False, quality_admitted=False,
            Web_updated=False, release_runtime_complete=False)}
    body.pop('sha256', None)
    return {**body, 'sha256': sha256(encoded(body)).hexdigest()}


def validate_binding(name, binding):
    expected = resolve_profile(name)
    if binding != expected:
        raise ValueError('Selected unified numerical source or environment changed')
    return expected
