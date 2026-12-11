"""Read a typed terminal CV failure only from this fresh retained-C12 attempt.

This service adapter does not change or interpret numerical output. Missing,
ambiguous or inconsistent evidence leaves the original subprocess error intact.
"""
import json
from pathlib import Path
import stat

from .compact_runtime_v1 import inside
from .cv_failure_diagnostics_v1 import CODE, SourcePathsIncomplete
from .dataset_layout_v1 import digest
from .retained_numerical_runtime_v1 import numerical_binding, verify as verify_retained
from .worker_contract_v1 import WorkerIdentity


def _read(path, *, limit=65536):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('Unshared regular diagnostic file required')
    with path.open('rb') as stream:
        body = stream.read(limit + 1)
    if len(body) > limit:
        raise ValueError('Nested diagnostic exceeds its bound')

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('Duplicate diagnostic key')
            value[key] = item
        return value

    def invalid(value):
        raise ValueError('Nonfinite diagnostic number')

    value = json.loads(body, object_pairs_hook=unique, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError('Diagnostic object required')
    return value


def _owned(root, path):
    return inside(root, path.relative_to(root).as_posix())


def _verified(root, numerical, request, expected_numerical_request):
    root = Path(root).resolve()
    numerical = _owned(root, Path(numerical))
    identity = WorkerIdentity(**request['_worker_identity'])
    storage = Path(request['_artifact_storage']).resolve()
    folder = storage / 'attempts' / identity.run_id / identity.attempt_id
    if (numerical != folder / 'numerical'
            or Path(request['output']).resolve() != folder / 'output'
            or expected_numerical_request['profile_binding'] != request['profile_binding']
            or request['profile_binding']['schema_version'] not in
                ('unified-cad/4.0', 'unified-cad/5.0', 'unified-cad/6.0')):
        raise ValueError('Nested failure is outside the current worker attempt')
    source = Path(request['source']).resolve()
    if (digest(source) != request['input_sha256']
            or Path(expected_numerical_request['source']).resolve() != source
            or Path(expected_numerical_request['output']) != numerical / 'output'
            or _read(_owned(root, numerical / 'request.json'), limit=16 * 1024**2)
                != expected_numerical_request):
        raise ValueError('Nested source/request differs')

    baseline = _owned(root, numerical / 'output/private/c12-baseline')
    attempts = _owned(root, baseline / 'attempts')
    # This route creates exactly one new C12 attempt. Do not search history or
    # select a convenient failure from multiple attempts.
    iterator = attempts.iterdir()
    entries = []
    for entry in iterator:
        entries.append(entry)
        if len(entries) > 1:
            break
    if len(entries) != 1:
        raise ValueError('Exactly one current C12 attempt required')
    child = _owned(root, entries[0])
    if not child.is_dir():
        raise ValueError('C12 attempt directory required')
    child_request = _read(_owned(root, child / 'request.json'), limit=16 * 1024**2)
    child_identity = WorkerIdentity(**child_request['_worker_identity'])
    normalized_identity = child_identity.record()
    c12 = numerical_binding(root)
    if (child.name != child_identity.attempt_id or child_identity.version != 1
            or child_identity.proposal_id is not None or child_identity.page_index is not None
            or Path(child_request['output']) != child / 'output'
            or Path(child_request['_artifact_storage']) != baseline
            or Path(child_request['source']).resolve() != source
            or child_request['input_sha256'] != request['input_sha256']
            or child_request['profile_binding'] != c12
            or request['profile_binding']['numerical_base_profile_sha256'] != c12['sha256']
            or child_request['options'] != {
                **expected_numerical_request['options'], 'profile': c12['name']}):
        raise ValueError('C12 identity/source/options/binding differs')

    for directory, names in (
            (child, ('sealed-result.json', 'result-manifest.json', 'runtime-after-seal.json')),
            (numerical, ('unified-result.json', 'result-manifest.json'))):
        if any(_owned(root, directory / name).exists() for name in names):
            raise ValueError('Successful publication cannot be a source-graph failure')
    terminal = {'ok': False, 'code': CODE}
    if any(_read(_owned(root, child / name)) != terminal
           for name in ('status.json', 'child-failure.json')):
        raise ValueError('C12 terminal cause differs')
    context = _read(_owned(root, child / 'child-context-error.json'))
    if (context.get('schema_version') != 'worker-failure/1.0'
            or context.get('stage') != 'child' or context.get('code') != CODE
            or context.get('error_type') != 'SourcePathsIncomplete'
            or WorkerIdentity(**context['identity']).record() != normalized_identity):
        raise ValueError('C12 terminal error identity differs')
    diagnostic = _read(_owned(root, child / 'cv-source-failure.json'))
    if (diagnostic.get('schema_version') != 'cv-source-failure/1.0'
            or diagnostic.get('code') != CODE or diagnostic.get('stage') != 'source_graph'
            or diagnostic.get('reason') not in
                ('skeleton_pixel_budget', 'source_path_budget', 'source_graph_incomplete')
            or diagnostic.get('intake_succeeded') is not True
            or diagnostic.get('conversion_completed') is not False
            or diagnostic.get('input_sha256') != request['input_sha256']
            or WorkerIdentity(**diagnostic['identity']).record() != normalized_identity):
        raise ValueError('C12 source diagnostic differs')
    counters = diagnostic.get('counters')
    allowed = {'pixels', 'pixel_edges', 'traced_edges', 'paths',
               'junction_pixels', 'isolated_pixels'}
    if (not isinstance(counters, dict) or set(counters) - allowed
            or any(type(value) is not int or value < 0 for value in counters.values())):
        raise ValueError('Invalid source counters')
    _, proof = verify_retained(root, full=True)
    if proof['original_C12_sha256'] != c12['sha256'] or proof['full'] is not True:
        raise ValueError('Retained failure runtime differs')
    if digest(source) != request['input_sha256']:
        raise ValueError('Source changed during failure verification')
    return SourcePathsIncomplete(diagnostic)


def verified_nested_cv_failure(root, numerical, request, expected_numerical_request):
    """Return a verified typed failure, otherwise preserve the caller's error.

    Call only after the current numerical subprocess failed. Budget/lease errors
    remain with the supervising parent and never enter this receipt reader.
    """
    try:
        return _verified(root, numerical, request, expected_numerical_request)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
