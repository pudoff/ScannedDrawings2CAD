"""Experimental numerical composition identity; Web/runtime release is separate."""
from hashlib import sha256
from pathlib import Path
from typing import Literal

from .dch_candidate_contract_v12 import ProcessingOptions as C12Options, resolve_profile as c12_binding
from .candidate_runtime_binding_v1 import required_paths
from .dataset_layout_v1 import digest, encoded

ROOT = Path(__file__).resolve().parents[2]
NAME = 'native_cad_unified_draft'
SCHEMA = 'unified-cad/1.0'
ROOTS = ('scripts/run_unified_candidate_v1.py', 'src/cad_recovery/unified_pipeline_v1.py',
         'src/cad_recovery/unified_contract_v1.py', 'scripts/service_dch_candidate_v12.py')


class ProcessingOptions(C12Options):
    profile: Literal['native_cad_unified_draft'] = NAME


def resolve_profile(name=NAME):
    if name != NAME:
        raise ValueError('Unified numerical candidate required')
    base = c12_binding()
    paths = required_paths(ROOT, ROOTS, base['code'])
    code = {name:digest(ROOT/name) for name in sorted(paths)}
    if any(code[name] != value for name, value in base['code'].items()):
        raise ValueError('The numerical C12 ancestor was changed')
    body = {**base, 'schema_version':SCHEMA, 'name':NAME, 'code':code,
            'definition':{**base['definition'], 'unified_revision':'1.0'},
            'numerical_base_profile_sha256':base['sha256'],
            'runtime_binding':dict(version='unified-local-import-closure/1.0', roots=list(ROOTS),
                environment=base['runtime_binding']['environment'], dynamic_local_imports_must_be_bound=True,
                external_native_binary_closure_proven=False),
            'unified_policy':dict(base_conversions=1, base_strategy='isolated_exact_C12_child',
                supplemental_strategy='read_only_proposals_and_explicit_atomic_operations',
                source_CAD_used_in_inference=False, training_performed=False,
                physical_units_confirmed=False, quality_admitted=False, Web_updated=False,
                release_runtime_complete=False)}
    body.pop('sha256', None)
    return {**body, 'sha256':sha256(encoded(body)).hexdigest()}


def validate_binding(name, binding):
    expected = resolve_profile(name)
    if binding != expected:
        raise ValueError('Unified numerical source or environment changed')
    return expected
