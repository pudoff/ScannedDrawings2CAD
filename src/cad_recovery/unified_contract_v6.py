"""Opt-in source-bound recovery after the independently sealed C12 child."""
from copy import deepcopy
from hashlib import sha256
from typing import Literal

from .unified_contract_v4 import ROOT, GENERATED_ANCHOR, resolve_profile as selected_binding
from .unified_contract_v5 import resolve_profile as compact_binding
from .dch_candidate_contract_v12 import ProcessingOptions as C12Options
from .candidate_runtime_binding_v1 import required_paths
from .dataset_layout_v1 import digest, encoded
from .defense_postprocess_v1 import POLICY

NAME = 'native_cad_defense_draft'
SCHEMA = 'unified-cad/6.0'
ROOTS = ('scripts/run_unified_candidate_v6.py', 'src/cad_recovery/unified_pipeline_v6.py',
         'src/cad_recovery/unified_contract_v6.py', 'src/cad_recovery/defense_postprocess_v1.py')


class ProcessingOptions(C12Options):
    profile: Literal['native_cad_defense_draft'] = NAME


def resolve_profile(name=NAME):
    if name != NAME:
        raise ValueError('Defense recovery profile required')
    selected, compact = selected_binding(), compact_binding()
    paths = required_paths(ROOT, ROOTS, compact['code'])-{GENERATED_ANCHOR}
    code = {path: digest(ROOT/path) for path in sorted(paths)}
    if any(code[path] != checksum for path, checksum in compact['code'].items()):
        raise ValueError('Retained C12/compact parent code changed')
    body = {**deepcopy(compact), 'name': NAME, 'schema_version': SCHEMA, 'code': code,
            'definition': {**compact['definition'], 'unified_revision': '6.0',
                           'postprocess': deepcopy(POLICY)},
            'selected_default_profile_sha256': selected['sha256'],
            'compact_parent_profile_sha256': compact['sha256'],
            'runtime_binding': {**compact['runtime_binding'], 'roots': list(ROOTS)},
            'unified_policy': {**compact['unified_policy'], 'default_profile_changed': False,
                              'default_profile_name_changed': False,
                              'sealed_C12_child_unchanged': True,
                              'postprocess_quality_admitted': False,
                              'recognition_changes_have_separate_evidence': True}}
    body.pop('sha256', None)
    return {**body, 'sha256': sha256(encoded(body)).hexdigest()}


def validate_binding(name, binding):
    expected = resolve_profile(name)
    if expected != binding:
        raise ValueError('Defense recovery binding changed')
    return expected
