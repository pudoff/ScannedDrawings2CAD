"""Orchestration barriers around one isolated C12 ancestor and its final seal.

Numerical conversion, OCR and artifact sealing are mocked here; real source
files, requests and receipts exercise orchestration without rerunning C12.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from cad_recovery import unified_pipeline_v1 as pipeline
from cad_recovery.dataset_layout_v1 import digest, read


def fail_if_called(*args, **kwargs):
    pytest.fail('A downstream operation ran before its precondition was checked')


def test_resume_requires_sealable_basename_before_reading_or_copying(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'resolve_profile', lambda: {'sha256': 'a' * 64})
    for name in ('read', '_verified_base', '_copy_baseline', 'write_json', 'Storage'):
        monkeypatch.setattr(pipeline, name, fail_if_called)
    output = tmp_path / 'attempt' / 'different-name'
    request = output / 'private/c12-baseline/attempts/base/request.json'

    with pytest.raises(ValueError, match='attempt/output'):
        pipeline.complete_from_base(request, output, {})

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('mismatch', ['source_hash', 'source_path', 'options', 'profile'])
def test_baseline_requires_exact_source_options_and_ancestor(tmp_path, monkeypatch, mismatch):
    source = tmp_path / 'source.png'
    source.write_bytes(b'original scan bytes')
    options = pipeline.ProcessingOptions()
    binding = {'sha256': 'a' * 64}
    request = dict(source=str(source), input_sha256=digest(source), profile_binding=binding,
                   options={**options.model_dump(), 'profile': pipeline.CANDIDATE})
    if mismatch == 'source_hash':
        source.write_bytes(b'replaced scan bytes')
    elif mismatch == 'source_path':
        alias = tmp_path / 'other.png'
        alias.write_bytes(source.read_bytes())
        request['source'] = str(alias)
    elif mismatch == 'options':
        request['options']['render_dpi'] = 144.0
    else:
        request['profile_binding'] = {'sha256': 'b' * 64}
    path = tmp_path / 'request.json'
    pipeline.write_json(path, request)
    monkeypatch.setattr(pipeline, 'c12_binding', lambda: binding)
    monkeypatch.setattr(pipeline, 'Storage', fail_if_called)
    monkeypatch.setattr(pipeline, 'validate_c12_public', fail_if_called)

    # No status, seal or numerical artifacts exist. The mismatch must be
    # rejected before trying to reuse any of them.
    with pytest.raises(ValueError, match='requested source, options and exact ancestor'):
        pipeline._verified_base(path, source.resolve(), options)


@pytest.fixture
def sealed_resume(tmp_path, monkeypatch):
    """Minimal page-free ancestor isolates publication and post-seal checks."""
    output = tmp_path / 'attempt' / 'output'
    attempt = output / 'private/c12-baseline/attempts/base'
    attempt.mkdir(parents=True)
    source = tmp_path / 'source.png'
    source.write_bytes(b'original scan bytes')
    binding = {'sha256': 'b' * 64, 'code': {}}
    request = dict(source=str(source), input_sha256=digest(source), output=str(attempt / 'output'),
                   profile_binding={'sha256': 'a' * 64}, _worker_identity={'attempt_id': 'base'})
    request_path = attempt / 'request.json'
    pipeline.write_json(request_path, request)
    pipeline.write_json(attempt / 'result-manifest.json', {'ancestor': 'sealed'})
    pipeline.write_json(attempt / 'runtime-after-seal.json', {'local_closure_verified': True})
    report = dict(pages=[], page_count=0, status='completed', source_sha256=request['input_sha256'],
                  limitations=[], parameters={}, processing_execution={}, dch_candidate={},
                  paired_dimension_integration={}, elapsed_seconds=1.)
    state = SimpleNamespace(output=output, source=source, request=request, request_path=request_path,
                            binding=binding, report=report, sealed=False, after_seal=None,
                            verified=0, checked=0, observed=0, seal_calls=0)
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'resolve_profile', lambda: deepcopy(binding))

    def verified(path, actual_source, options):
        assert path == request_path
        assert actual_source == source
        assert options == pipeline.ProcessingOptions()
        state.verified += 1
        return deepcopy(request), deepcopy(report), {'ancestor': 'sealed'}

    def checked(name, actual):
        assert name == pipeline.NAME and actual == binding
        state.checked += 1
        if state.sealed and state.after_seal == 'binding':
            raise ValueError('Profile changed after sealing')
        return deepcopy(binding)

    def observed(root, code):
        assert root == tmp_path and code == {}
        state.observed += 1
        if state.sealed and state.after_seal == 'runtime':
            raise ValueError('Loaded runtime changed after sealing')
        return []

    class Storage:
        def __init__(self, settings):
            assert settings.root == output.parent

        def seal(self, attempt_root, summary):
            assert attempt_root == output.parent
            assert summary['processing_profile'] == binding
            assert (output / 'report.json').is_file()
            state.seal_calls += 1
            state.sealed = True
            pipeline.write_json(attempt_root / 'result-manifest.json', {'mock_seal': True})
            if state.after_seal == 'source':
                source.write_bytes(b'source replaced while calculating inventory')
            return 'result-manifest.json'

        def manifest(self, summary):
            assert summary == {'status': 'completed', 'manifest': 'result-manifest.json'}
            return output.parent / summary['manifest'], {'mock_seal': True}

    monkeypatch.setattr(pipeline, '_verified_base', verified)
    monkeypatch.setattr(pipeline, '_copy_baseline', lambda *args: None)
    monkeypatch.setattr(pipeline, '_recognizer', lambda *args: fail_if_called)
    monkeypatch.setattr(pipeline, 'validate_public', lambda *args: True)
    monkeypatch.setattr(pipeline, 'validate_binding', checked)
    monkeypatch.setattr(pipeline, 'observed', observed)
    monkeypatch.setattr(pipeline, 'Storage', Storage)
    return state


@pytest.mark.parametrize('changed', ['source', 'binding', 'runtime'])
def test_post_seal_change_never_publishes_success_receipt(sealed_resume, changed):
    state = sealed_resume
    state.after_seal = changed

    with pytest.raises(ValueError, match='changed|Source changed'):
        pipeline.complete_from_base(state.request_path, state.output, {})

    assert state.verified == 2  # The immutable ancestor was checked twice.
    assert state.seal_calls == 1
    assert (state.output.parent / 'result-manifest.json').is_file()
    assert not (state.output.parent / 'unified-result.json').exists()


def test_report_source_identity_must_match_the_sealed_ancestor(sealed_resume):
    state = sealed_resume
    state.report['source_sha256'] = 'f' * 64

    with pytest.raises(ValueError, match='Source changed'):
        pipeline.complete_from_base(state.request_path, state.output, {})

    assert state.seal_calls == 1
    assert not (state.output.parent / 'unified-result.json').exists()


def test_success_receipt_is_published_only_after_rechecks(sealed_resume):
    state = sealed_resume
    report = pipeline.complete_from_base(state.request_path, state.output, {})
    receipt = read(state.output.parent / 'unified-result.json')

    assert state.verified == 2 and state.seal_calls == 1
    assert state.checked == 2 and state.observed == 2
    assert receipt['complete'] is True
    assert receipt['source_sha256'] == state.request['input_sha256'] == digest(state.source)
    assert receipt['profile_sha256'] == state.binding['sha256']
    assert receipt['production_admitted'] is False and receipt['Web_updated'] is False
    assert report['unified_integration']['base_conversion_count'] == 1
    assert report['unified_integration']['quality_admitted'] is False
    assert report['runtime_binding_verification']['local_closure_verified'] is True
    assert read(state.output / 'runtime-binding.json')['full_release_runtime_qualified'] is False


def test_original_bound_observations_are_read_before_publishing_the_clone(sealed_resume, monkeypatch):
    state = sealed_resume
    original = Path(state.request['output'])
    page = dict(page_index=0, status='completed', artifacts={'native_annotations': 'page-001-native-annotations.json'})
    state.report.update(pages=[page], page_count=1)
    observations = dict(binding=dict(
        ocr={'path': str(original / 'page-001-ocr.json'), 'sha256': 'c' * 64},
        ocr_source={'path': str(original / 'page-001-processed.png'), 'sha256': 'd' * 64}))
    packet, document = object(), object()
    masks = {key: object() for key in ('residual', 'geometry_owned', 'annotation_owned')}
    events = []

    def load(folder, current_page, root):
        assert folder == original and folder != state.output
        assert current_page == page
        events.append('original-observations')
        return dict(packet=packet, annotations=observations, doc=document, **masks,
                    paired_relations=None, paired_transfer=None,
                    annotation_report={'consumed_ocr_line_ids': ['already-owned']})

    dimensions = dict(coverage={}, rejections=[])
    arcs = dict(operations=[], coverage={}, rejections=[])

    def propose(actual_packet, actual_annotations, actual_doc, **kwargs):
        assert actual_packet is packet and actual_doc is document
        assert actual_annotations is observations
        assert all(kwargs[key] is mask for key, mask in masks.items())
        assert kwargs['consumed_ocr_line_ids'] == ['already-owned']
        events.append('propose')
        return dimensions

    def propose_arcs(actual_packet, actual_annotations, actual_doc):
        assert actual_packet is packet and actual_doc is document
        assert actual_annotations is observations
        return arcs

    def finalize(folder, current_page, actual_packet, actual_annotations, result, binding, *, arc_repairs):
        assert folder == state.output and folder != original
        assert current_page == page and actual_packet is packet
        assert actual_annotations is observations and result is dimensions and arc_repairs is arcs
        assert binding == state.binding
        events.append('publish-clone')
        return {'new_dimensions': 0}

    monkeypatch.setattr(pipeline, 'load_c12_page', load)
    monkeypatch.setattr(pipeline, 'propose', propose)
    monkeypatch.setattr(pipeline, 'propose_arcs', propose_arcs)
    monkeypatch.setattr(pipeline, 'finalize_page', finalize)
    pipeline.complete_from_base(state.request_path, state.output, {})

    assert events == ['original-observations', 'propose', 'publish-clone']
    assert read(state.output.parent / 'unified-result.json')['complete'] is True


def test_resume_requires_its_own_nested_request_before_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'resolve_profile', lambda: {'sha256': 'a' * 64})
    monkeypatch.setattr(pipeline, 'read', fail_if_called)
    output = tmp_path / 'attempt' / 'output'

    with pytest.raises(ValueError):
        pipeline.complete_from_base(tmp_path / 'historical/request.json', output, {})

    assert not list(tmp_path.iterdir())


def test_base_is_one_isolated_child_with_bound_input_and_options(tmp_path, monkeypatch):
    source = tmp_path / 'source.png'
    source.write_bytes(b'original scan bytes')
    output = tmp_path / 'attempt' / 'output'
    models = tmp_path / 'models'
    options = pipeline.ProcessingOptions(render_dpi=144.)
    binding = {'sha256': 'a' * 64}
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'c12_binding', lambda: binding)
    monkeypatch.setenv('PYTHONPATH', 'unrelated-live-repository')
    monkeypatch.setenv('PYTHONHOME', 'unrelated-python-runtime')
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[1:4] == ['-I', '-S', '-B']
        assert Path(command[-2]) == tmp_path
        request = read(command[-1])
        assert request['source'] == str(source) and request['input_sha256'] == digest(source)
        assert request['options'] == {**options.model_dump(), 'profile': pipeline.CANDIDATE}
        assert request['profile_binding'] == binding
        assert Path(request['output']).parent == Path(command[-1]).parent
        assert request['_worker_identity']['attempt_id'] == Path(command[-1]).parent.name
        assert request['_worker_identity']['version'] == 1
        assert kwargs['cwd'] == tmp_path
        assert 'PYTHONPATH' not in kwargs['env'] and 'PYTHONHOME' not in kwargs['env']
        assert kwargs['env']['CAD_DEMO_OCR_MODELS'] == str(models)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pipeline.subprocess, 'run', run)
    request_path = pipeline._run_base(source, output, options, models)

    assert len(calls) == 1
    assert request_path.is_relative_to(output / 'private/c12-baseline')
    assert request_path.is_file()


def test_failed_child_is_not_reused_as_a_complete_baseline(tmp_path, monkeypatch):
    source = tmp_path / 'source.png'
    source.write_bytes(b'original scan bytes')
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'c12_binding', lambda: {'sha256': 'a' * 64})
    monkeypatch.setattr(pipeline.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=2))

    with pytest.raises(RuntimeError, match='C12 baseline failed'):
        pipeline._run_base(source, tmp_path / 'attempt/output', pipeline.ProcessingOptions(), tmp_path / 'models')

    assert not list(tmp_path.rglob('unified-result.json'))
