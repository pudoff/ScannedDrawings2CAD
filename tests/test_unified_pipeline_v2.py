"""Selected C12 publication must not change geometry or invoke M6 additions."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from cad_recovery import unified_contract_v2 as contract
from cad_recovery import unified_pipeline_v2 as pipeline
from cad_recovery.dataset_layout_v1 import digest, read


@pytest.fixture
def selected(tmp_path, monkeypatch):
    output = tmp_path/'attempt/output'
    attempt = output/'private/c12-baseline/attempts/base'
    baseline = attempt/'output'
    baseline.mkdir(parents=True)
    source = tmp_path/'source.png'
    source.write_bytes(b'original source')
    binding = dict(sha256='b'*64, code={}, numerical_base_profile_sha256='a'*64)
    request = dict(source=str(source), input_sha256=digest(source), output=str(baseline),
        profile_binding={'sha256': 'a'*64}, _worker_identity={'attempt_id': 'base'})
    request_path = attempt/'request.json'
    pipeline.write_json(request_path, request)
    pipeline.write_json(attempt/'result-manifest.json', {'sealed': True})
    pipeline.write_json(attempt/'runtime-after-seal.json', {'local_closure_verified': True})
    for name in ('page-001.dxf', 'page-001-dxf.png', 'page-001-native-annotations.json'):
        (baseline/name).write_bytes(('unaltered '+name).encode())
    (baseline/'private/page-001').mkdir(parents=True)
    (baseline/'private/page-001/residual.png').write_bytes(b'exact residual')
    page = dict(page_index=0, status='needs_review', artifacts={
        'dxf': 'page-001.dxf', 'dxf_preview': 'page-001-dxf.png',
        'native_annotations': 'page-001-native-annotations.json'})
    report = dict(pages=[page], page_count=1, status='needs_review', source_sha256=request['input_sha256'],
        limitations=['C12 limitations retained'], parameters={}, processing_execution={}, dch_candidate={},
        paired_dimension_integration={}, elapsed_seconds=1.)
    state = SimpleNamespace(output=output, baseline=baseline, source=source, request=request,
        request_path=request_path, binding=binding, report=report, verified=0, sealed=False, change=None)
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'resolve_profile', lambda: deepcopy(binding))

    def verified(*args):
        state.verified += 1
        return deepcopy(request), deepcopy(report), {'sealed': True}

    def checked(name, actual):
        assert name == pipeline.NAME and actual == binding
        if state.sealed and state.change == 'binding':
            raise ValueError('Binding changed after seal')
        return deepcopy(binding)

    def observed(*args):
        if state.sealed and state.change == 'runtime':
            raise ValueError('Runtime changed after seal')
        return []

    class Storage:
        def __init__(self, settings):
            assert settings.root == output.parent

        def seal(self, root, summary):
            assert root == output.parent and summary['processing_profile'] == binding
            state.sealed = True
            pipeline.write_json(root/'result-manifest.json', {'sealed': True})
            if state.change == 'source':
                source.write_bytes(b'changed source')
            return 'result-manifest.json'

        def manifest(self, value):
            return output.parent/'result-manifest.json', {'sealed': True}

    monkeypatch.setattr(pipeline, '_verified_base', verified)
    monkeypatch.setattr(pipeline, 'validate_binding', checked)
    monkeypatch.setattr(pipeline, 'observed', observed)
    monkeypatch.setattr(pipeline, 'validate_c12_public', lambda *args: True)
    monkeypatch.setattr(pipeline, 'Storage', Storage)
    return state


def test_public_payload_matches_C12_including_private_masks(selected):
    s = selected
    result = pipeline.complete_from_base(s.request_path, s.output, {})
    proof = read(s.output/'unified-selection.json')
    assert len(proof['files']) == 4
    for row in proof['files']:
        assert (s.output/row['path']).read_bytes() == (s.baseline/row['path']).read_bytes()
    assert proof['additions'] == contract.DISABLED_ADDITIONS
    assert not any(proof['additions'].values())
    assert result['limitations'] == s.report['limitations']
    assert result['unified_integration']['base_conversion_count'] == 1
    assert result['unified_integration']['pages'][0]['new_dimensions'] == 0
    assert result['unified_integration']['pages'][0]['arc_joins'] == 0
    assert s.verified == 2
    assert read(s.output.parent/'unified-result.json')['complete'] is True
    assert result['unified_integration']['quality_admitted'] is False


@pytest.mark.parametrize('which', ['page-001.dxf', 'page-001-dxf.png',
                                  'page-001-native-annotations.json', 'private/page-001/residual.png'])
def test_changed_numerical_payload_rejected(selected, which):
    s = selected
    result = pipeline.complete_from_base(s.request_path, s.output, {})
    (s.output/which).write_bytes(b'not C12')
    with pytest.raises(ValueError, match='numerical payload changed'):
        pipeline.validate_public(s.output, result, s.binding)


@pytest.mark.parametrize('change', ['source', 'binding', 'runtime'])
def test_post_seal_change_has_no_success_receipt(selected, change):
    s = selected
    s.change = change
    with pytest.raises(ValueError, match='changed|Source changed'):
        pipeline.complete_from_base(s.request_path, s.output, {})
    assert s.verified == 2
    assert not (s.output.parent/'unified-result.json').exists()


def test_unowned_historical_attempt_cannot_be_relabelled(selected):
    with pytest.raises(ValueError):
        pipeline.complete_from_base(selected.source.parent/'historical/request.json', selected.output, {})
    assert selected.verified == 0


def test_one_child_only_and_no_new_OCR_in_parent(tmp_path, monkeypatch):
    source = tmp_path/'scan.png'
    source.write_bytes(b'source')
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'c12_binding', lambda: {'sha256': contract.C12_SHA256})
    calls = []

    def child(command, **kwargs):
        calls.append(command)
        assert command[1:4] == ['-I', '-S', '-B']
        request = read(command[-1])
        assert request['options']['profile'] == pipeline.CANDIDATE
        assert request['profile_binding']['sha256'] == contract.C12_SHA256
        assert kwargs['creationflags'] == getattr(pipeline.subprocess, 'CREATE_NO_WINDOW', 0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pipeline.subprocess, 'run', child)
    pipeline._run_base(source, tmp_path/'attempt/output', pipeline.ProcessingOptions(), tmp_path/'models')
    assert len(calls) == 1
    tree = ast.parse(Path(pipeline.__file__).read_text('utf8'))
    imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any(name and any(token in name for token in (
        'unified_pipeline_v1', 'unified_annotation_candidates', 'unified_arc_candidates',
        'unified_page_finalizer', 'native_dimension_recovery', 'diameter_shelf')) for name in imports)
    assert not hasattr(pipeline, '_recognizer')


def test_contract_pins_exact_ancestor_and_disabled_selection(tmp_path, monkeypatch):
    name = 'src/base.py'
    (tmp_path/'src').mkdir()
    (tmp_path/name).write_bytes(b'original C12')
    ancestor = dict(sha256=contract.C12_SHA256, code={name: digest(tmp_path/name)},
        definition={}, runtime_binding={'environment': {}})
    monkeypatch.setattr(contract, 'ROOT', tmp_path)
    monkeypatch.setattr(contract, 'c12_binding', lambda: deepcopy(ancestor))
    monkeypatch.setattr(contract, 'required_paths', lambda *args: {name})
    selected = contract.resolve_profile()
    assert selected['schema_version'] == 'unified-cad/2.0'
    assert selected['sha256'] != ancestor['sha256']
    assert selected['unified_policy']['additions'] == contract.DISABLED_ADDITIONS
    assert selected['code'] == ancestor['code']
    (tmp_path/name).write_bytes(b'changed base')
    with pytest.raises(ValueError, match='ancestor was changed'):
        contract.resolve_profile()
    ancestor['sha256'] = 'f'*64
    with pytest.raises(ValueError, match='ancestor differs'):
        contract.resolve_profile()
