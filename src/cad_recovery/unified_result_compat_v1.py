"""Read sealed historical results without rebinding them to an installed profile.

This boundary is independent of every current resolve_profile/validate_binding
factory. A result stays immutable and readable even when its old runtime is no
longer installed. Availability of the exact recorded profile is only metadata;
execution still requires the worker's verified runtime and a new run/version.
"""
from copy import deepcopy
import hashlib
import json
import re

SCHEMA = 'unified-result-view/1.0'
RESULT_SCHEMAS = ('service-result/1.0', 'service-result/2.0')
REPORT_LIMIT = 64 * 1024**2
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(label + ' must be a mapping')
    return value


def _digest(value, label):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(label + ' must be a recorded SHA-256')
    return value


def _profile(value):
    _mapping(value, 'Recorded profile')
    if any(not isinstance(value.get(key), str) or not value[key] for key in ('name', 'schema_version')):
        raise ValueError('Recorded profile name/schema is absent')
    _digest(value.get('sha256'), 'Recorded profile identity')
    return value


def _version_view(report, manifest, profile):
    # These are distinct identities. In particular "processing-profile/12.0"
    # does not mean C12, and a compact/runtime SHA is not a numerical profile.
    numerical_sha = None
    numerical_origin = None
    ancestor = None
    if profile:
        if 'numerical_profile_sha256' in profile:
            numerical_sha = _digest(profile['numerical_profile_sha256'], 'Numerical profile identity')
            numerical_origin = 'recorded_numerical_profile_sha256'
        elif profile['schema_version'] in ('unified-cad/1.0', 'unified-cad/2.0', 'unified-cad/3.0', 'unified-cad/4.0', 'unified-cad/5.0', 'unified-cad/6.0'):
            numerical_sha = profile['sha256']
            numerical_origin = 'direct_unified_numerical_profile'
        if 'numerical_base_profile_sha256' in profile:
            ancestor = _digest(profile['numerical_base_profile_sha256'], 'Numerical ancestor identity')
    runtime = {key: deepcopy(report[key]) for key in
               ('service_runtime_binding', 'service_runtime', 'runtime_binding_verification') if key in report}
    return dict(result_metadata_schema=manifest['schema_version'], report_metadata_schema=report.get('schema_version'),
                processing_profile_schema=profile.get('schema_version') if profile else None,
                numerical_profile_sha256=numerical_sha, numerical_identity_origin=numerical_origin,
                numerical_ancestor_sha256=ancestor, recorded_runtime_fields=runtime or None)


def describe_report(report, manifest, run, *, document=None, executable_profiles=()):
    """Describe already verified JSON, preserving all recorded profile fields.

    Use load_result() for disk/HTTP consumers. This pure function checks agreement
    between stored records; it does not verify a seal or authorize execution.
    executable_profiles must come from the caller's verified installed catalog,
    not from uploaded JSON or the historical result itself.
    """
    report, manifest, run = deepcopy(report), deepcopy(manifest), deepcopy(run)
    for label, item in (('Report', report), ('Manifest', manifest), ('Run', run)):
        _mapping(item, label)
    if run.get('status') != 'completed':
        raise ValueError('Only completed immutable results may be read')
    if manifest.get('schema_version') not in RESULT_SCHEMAS:
        raise ValueError('Unsupported result metadata schema')
    summary = _mapping(manifest.get('summary'), 'Sealed summary')
    if 'summary' in run and run['summary'] != summary:
        raise ValueError('SQL and sealed summaries disagree')
    for key in ('status', 'page_count'):
        if key in summary and key in report and summary[key] != report[key]:
            raise ValueError('Report and sealed summary disagree: ' + key)
    options = _mapping(run.get('options', {}), 'Stored options')
    profile = report.get('processing_profile')
    if profile is not None:
        _profile(profile)
    if summary.get('processing_profile') != profile:
        raise ValueError('Report and sealed profile identities disagree')
    if '_profile_binding' in options and options['_profile_binding'] != profile:
        raise ValueError('Stored request and result profile identities disagree')
    if profile is not None and 'profile' in options and options['profile'] != profile['name']:
        raise ValueError('Stored request uses a different profile name')
    recorded_options = report.get('processing_options')
    if recorded_options is not None:
        _mapping(recorded_options, 'Report processing options')
        if profile and recorded_options.get('profile') != profile['name']:
            raise ValueError('Report options use a different profile name')
        if 'processing_options' in summary and summary['processing_options'] != recorded_options:
            raise ValueError('Report and sealed processing options disagree')
        if 'options' in run:
            public_options = {key:value for key,value in options.items() if not key.startswith('_')}
            if public_options != recorded_options:
                raise ValueError('Stored request and report processing options disagree')
    source_sha = _digest(report.get('source_sha256'), 'Result source identity')
    if document is not None:
        _mapping(document, 'Document')
        if document.get('input_sha256') != source_sha:
            raise ValueError('Result belongs to another document source')
        if 'job_id' in run and str(run['job_id']) != str(document.get('id')):
            raise ValueError('Result belongs to another document')
    installed = [deepcopy(_profile(item)) for item in executable_profiles]
    available = profile is not None and any(item == profile for item in installed)
    return dict(schema_version=SCHEMA, read_only=True, report=report, summary=summary,
                processing_profile=deepcopy(profile), processing_options=deepcopy(recorded_options),
                source_sha256=source_sha,
                history_kind='unversioned_result' if profile is None else
                    ('installed_profile_result' if available else 'historical_profile_result'),
                versions=_version_view(report, manifest, profile),
                new_run_policy=dict(recorded_profile_available=available, new_version_required=True,
                                    verified_worker_runtime_required=True, execution_authorized=False),
                consistency_checked=dict(SQL_summary='summary' in run, request_binding='_profile_binding' in options,
                                         document_source=document is not None),
                seal_verified=False)


def _unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('Duplicate result JSON key: ' + key)
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError('Non-finite result JSON constant: ' + value)


def load_result(files, run, *, document=None, executable_profiles=(), report_limit=REPORT_LIMIT):
    """Read via the existing sealed Storage interface; never update stored data.

    v2 Storage verifies the whole nested evidence inventory. For v1, the public
    report is separately hash/size-checked; the weaker historical seal is exposed
    rather than mislabelled as full nested verification. Downloads keep using
    Storage.artifact() and its per-file verification.
    """
    if type(report_limit) is not int or report_limit <= 0:
        raise ValueError('Positive result report limit required')
    run = deepcopy(run)
    manifest_path, manifest = files.manifest(run)
    if manifest.get('schema_version') not in RESULT_SCHEMAS:
        raise ValueError('Unsupported result metadata schema')
    entries = manifest.get('files', [])
    matches = [row for row in entries if row.get('path') == 'output/report.json']
    if len(matches) != 1:
        raise ValueError('Exactly one sealed public report is required')
    entry = matches[0]
    if (type(entry.get('size_bytes')) is not int or not 0 <= entry['size_bytes'] <= report_limit
            or sum(row.get('id') == entry.get('id') for row in entries) != 1):
        raise ValueError('Invalid public report size or identity')
    _digest(entry.get('sha256'), 'Report artifact identity')
    report_path, checked = files.artifact(run, entry['id'])
    if checked != entry or report_path.resolve() != (manifest_path.parent/'output/report.json').resolve():
        raise ValueError('Storage returned another public report')
    with report_path.open('rb') as stream:
        data = stream.read(report_limit+1)
    if len(data) != entry['size_bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
        raise ValueError('Public report changed during read')
    report = json.loads(data, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    view = describe_report(report, manifest, run, document=document, executable_profiles=executable_profiles)
    view.update(seal_verified=True, manifest_sha256=run['manifest']['sha256'],
                report_sha256=entry['sha256'],
                integrity_scope='nested_inventory' if manifest['schema_version'] == 'service-result/2.0'
                                else 'manifest_and_public_report')
    return view
