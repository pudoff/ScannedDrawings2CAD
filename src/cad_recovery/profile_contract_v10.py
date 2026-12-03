"""Binding for the arrow and ARC recovery pass over the historical v9 core."""
from hashlib import sha256

from . import profile_contract_v9 as previous
from .dataset_layout_v1 import digest, encoded

HISTORICAL = 'processing-profile/10.0'
SCHEMA = 'processing-profile/11.0'
SCHEMAS = (HISTORICAL, SCHEMA)
RECOVERY_FILES = (
    'src/cad_recovery/profile_contract_v10.py',
    'src/cad_recovery/profile_pipeline_v10.py',
    'src/cad_recovery/native_dimension_recovery_v1.py',
    'src/cad_recovery/cad_editor_geometry_v1.py',
    'src/cad_recovery/sealed_child_v4.py',
    'scripts/compact_child_v1.py',
)
# The v10 entry still uses the original recovery strategy. Keep the identity
# published before the dispatcher gained a second strategy.
V10_HASHES = {
    'src/cad_recovery/cad_editor_geometry_v1.py': '9ba494c1c525e207bd0c12c4430020eff0138dac530078cb606421d2e629b298',
    'src/cad_recovery/profile_contract_v10.py': '04fa9098a249a9e8af605f9088302d08a4dea3ac18847ae9b770f068471fee23',
    'src/cad_recovery/profile_pipeline_v10.py': '23c3e3b8cf2218ae9d1c8f1a9145a9dfa809eea0e9272ff29a2e3dea267b908b',
    'src/cad_recovery/native_dimension_recovery_v1.py': 'fc51e7b578d7856b4fe3444f4b57298fe487a17b82eefc210f47ac8b8412c681',
    'src/cad_recovery/sealed_child_v4.py': 'd5dea2db6932a11e53d1173984d5642a5f38554b4106e63cba741b467071e2be',
    'scripts/compact_child_v1.py': '21655476bddd3d8982721827ea90ba70c1507a03c0b6c73d4e870d6ccda6ea81',
}


def bind(core, schema=SCHEMA):
    if schema == HISTORICAL:
        code = {name: V10_HASHES[name] if name in V10_HASHES else digest(previous.ROOT/name)
                for name in RECOVERY_FILES}
    else:
        files = (*RECOVERY_FILES, 'src/cad_recovery/native_dimension_recovery_v2.py')
        code = {name: digest(previous.ROOT/name) for name in files}
    body = {**core, 'schema_version': schema, 'core_binding': core,
            'code': {**core['code'], **code}, 'arrow_dimension_recovery': {
                'version': '1.0' if schema == HISTORICAL else '2.0', 'physical_scale_confirmed': False}}
    body.pop('sha256', None)
    return {**body, 'sha256': sha256(encoded(body)).hexdigest()}


def resolve_profile(name):
    core = previous.resolve_profile(name)
    if core['schema_version'] in SCHEMAS or name != previous.CANDIDATE:
        return core
    return bind(core)


def validate_binding(name, value):
    if value and value.get('schema_version') in SCHEMAS:
        expected = resolve_profile(name)
        if expected['schema_version'] == SCHEMA and value['schema_version'] == HISTORICAL:
            expected = bind(expected['core_binding'], HISTORICAL)
        if value == expected:
            return expected
        raise previous.ProfileError('profile_contract_changed', 'Stored arrow recovery binding differs')
    return previous.validate_binding(name, value)


def install_table_compatibility():
    from . import web_tables_context_v7 as context
    baseline = context.validate_parent_profile

    def validate(report, manifest, document, run):
        profile = report.get('processing_profile', {})
        if profile.get('schema_version') not in SCHEMAS:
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
