"""Binding for the arrow and ARC recovery pass over the historical v9 core."""
from hashlib import sha256

from . import profile_contract_v9 as previous
from .dataset_layout_v1 import digest, encoded

SCHEMA = 'processing-profile/10.0'
RECOVERY_FILES = (
    'src/cad_recovery/profile_contract_v10.py',
    'src/cad_recovery/profile_pipeline_v10.py',
    'src/cad_recovery/native_dimension_recovery_v1.py',
    'src/cad_recovery/cad_editor_geometry_v1.py',
    'src/cad_recovery/sealed_child_v4.py',
    'scripts/compact_child_v1.py',
)


def bind(core):
    body = {**core, 'schema_version': SCHEMA, 'core_binding': core,
            'code': {**core['code'], **{name: digest(previous.ROOT/name) for name in RECOVERY_FILES}},
            'arrow_dimension_recovery': {'version': '1.0', 'physical_scale_confirmed': False}}
    body.pop('sha256', None)
    return {**body, 'sha256': sha256(encoded(body)).hexdigest()}


def resolve_profile(name):
    core = previous.resolve_profile(name)
    if core['schema_version'] == SCHEMA or name != previous.CANDIDATE:
        return core
    return bind(core)


def validate_binding(name, value):
    if value and value.get('schema_version') == SCHEMA:
        expected = resolve_profile(name)
        if value == expected:
            return expected
        raise previous.ProfileError('profile_contract_changed', 'Stored arrow recovery binding differs')
    return previous.validate_binding(name, value)


def install_table_compatibility():
    from . import web_tables_context_v7 as context
    baseline = context.validate_parent_profile

    def validate(report, manifest, document, run):
        profile = report.get('processing_profile', {})
        if profile.get('schema_version') != SCHEMA:
            return baseline(report, manifest, document, run)
        validate_binding(profile['name'], profile)
        summary, options = manifest['summary'], run['options']
        if (summary != run.get('summary') or summary.get('processing_profile') != profile
                or options.get('_profile_binding') != profile):
            raise ValueError('Stored parent binding differs from report')
        core = profile['core_binding']
        summary = {**summary, 'processing_profile': core}
        baseline({**report, 'processing_profile': core}, {**manifest, 'summary': summary}, document,
                 {**run, 'summary': summary, 'options': {**options, '_profile_binding': core}})
        return profile

    context.validate_parent_profile = validate
