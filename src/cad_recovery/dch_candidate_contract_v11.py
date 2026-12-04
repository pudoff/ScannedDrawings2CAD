"""Isolated C11: C8 geometry plus fresh source-bound native dimensions."""
import hashlib
from . import dch_candidate_contract_v8 as previous
from .dataset_layout_v1 import read, checked, encoded, digest

ROOT = previous.ROOT
REGISTRY = ROOT/'configs/dch-candidate-runtime-v11.json'
CANDIDATE, ProcessingOptions, ProfileError = previous.CANDIDATE, previous.ProcessingOptions, previous.ProfileError
EXTRA = {f'src/cad_recovery/{name}.py' for name in (
    'paired_linear_relations_v1', 'paired_dimension_transfer_v1', 'paired_dimension_review_v1',
    'residual_text_publication_v1', 'native_resolution_probe_v1', 'text_publication_native_v1',
    'text_context_stability_v1', 'paired_dimension_fresh_evidence_v1',
    'paired_dimension_integration_v1', 'dch_candidate_contract_v11', 'dch_candidate_pipeline_v11')}
REQUIRED = previous.REQUIRED | EXTRA | {'scripts/service_dch_candidate_v11.py'}


def resolve_profile(name=CANDIDATE):
    if name != CANDIDATE:
        raise ProfileError('profile_contract_changed', 'Source-bound dimension candidate required')
    registry = read(REGISTRY)
    if (registry.get('schema_version') != 'dch-candidate-runtime/11.0'
            or set(registry['code']) != REQUIRED or registry.get('production_admitted') is not False):
        raise ProfileError('profile_contract_changed', 'Incomplete paired dimension registry')
    for path, sha in registry['code'].items():
        checked(ROOT, dict(path=path, sha256=sha))
    core = previous.resolve_profile(name)
    body = {**core, 'schema_version':'processing-profile/dch/11.0',
        'core_binding':core['core_binding'], 'base_candidate_sha256':core['sha256'],
        'definition':{**core['definition'], 'dch_candidate_revision':'11.0'},
        'code':{**core['code'], **registry['code'], 'configs/dch-candidate-runtime-v11.json':digest(REGISTRY)},
        'CV_OCR_CAD_changed':dict(CV=False, OCR=True, CAD=True),
        'dch_continuation':dict(version='11.0', base='C8', source_cycle='fresh_paired_dimensions',
            production_admitted=False, quality_admitted=False), 'dch_registry_sha256':digest(REGISTRY)}
    body.pop('sha256', None)
    return {**body, 'sha256':hashlib.sha256(encoded(body)).hexdigest()}


def validate_binding(name, binding):
    expected = resolve_profile(name)
    if expected != binding:
        raise ProfileError('profile_contract_changed', 'Fresh dimension binding changed')
    return expected
