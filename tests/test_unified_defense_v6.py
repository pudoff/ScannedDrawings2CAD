from copy import deepcopy
import json

import ezdxf
import numpy as np
from PIL import Image
import pytest

from cad_recovery import defense_postprocess_v1 as composition
from cad_recovery import unified_service_profile_v1 as service
from cad_recovery.unified_contract_v6 import ProcessingOptions, NAME
from cad_recovery.nested_source_text_claims_v1 import Incomplete
from cad_recovery.digital_text_ruling_v1 import BudgetExceeded


def test_three_profiles_keep_default_and_have_distinct_explicit_names():
    assert service.ProcessingOptions().profile == 'native_cad_unified_draft'
    assert ProcessingOptions().profile == NAME == 'native_cad_defense_draft'
    assert set(service.NAMES) == {'native_cad_unified_draft', 'native_cad_compact_draft', NAME}
    for name in service.NAMES:
        assert service.ProcessingOptions(profile=name).profile == name
    assert len(set(service.LABELS.values())) == 3


def catalog(tmp_path, monkeypatch):
    path = 'configs/unified-numerical-v6.json'
    payload = dict(name=NAME, schema_version='unified-cad/6.0', sha256='d'*64,
                   selected_default_profile_sha256='a'*64)
    target = tmp_path/path
    target.parent.mkdir()
    target.write_text(json.dumps(payload), encoding='utf8')
    entry = dict(path=path, profile_name=NAME, schema_version='unified-cad/6.0', profile_sha256='d'*64)
    contract = dict(numerical={'profile_sha256': 'a'*64}, additional_numerical_profiles=[entry])
    index = dict(files=[dict(path=path, sha256=service.digest(target))])
    monkeypatch.setattr(service, 'ROOT', tmp_path)
    monkeypatch.setattr(service, 'load_distribution', lambda root: ({}, index, contract))
    return payload, target, entry, index


def test_defense_catalog_requires_exact_config_bytes_and_parent(tmp_path, monkeypatch):
    payload, target, entry, index = catalog(tmp_path, monkeypatch)
    assert service.resolve_profile(NAME) == payload
    target.write_text(json.dumps({**payload, 'selected_default_profile_sha256': 'e'*64}), encoding='utf8')
    with pytest.raises(service.ProfileError, match='bytes differ'):
        service.resolve_profile(NAME)
    index['files'][0]['sha256'] = service.digest(target)
    with pytest.raises(service.ProfileError, match='ancestor/schema differs'):
        service.resolve_profile(NAME)


@pytest.mark.parametrize('change', [dict(schema_version='unified-cad/5.0'), dict(path='configs/unified-numerical-v5.json')])
def test_defense_cannot_relabel_compact_profile(tmp_path, monkeypatch, change):
    _, _, entry, _ = catalog(tmp_path, monkeypatch)
    entry.update(change)
    with pytest.raises(service.ProfileError, match='not pinned'):
        service.resolve_profile(NAME)


@pytest.mark.parametrize('error,held', [
    (ValueError('unsupported source ownership'), True),
    (Incomplete('Source observation pair budget'), True),
    (Incomplete('Nested source group budget'), True),
    (BudgetExceeded('additional_source_query_budget'), True),
    (Incomplete('Cancelled'), False),
    (Incomplete('unexpected incomplete state'), False),
    (InterruptedError('Cancelled source text publication'), False),
    (RuntimeError('Source observation pair budget'), False),
    (RuntimeError('unexpected runtime failure'), False),
])
def test_component_hold_retains_baseline_and_later_components_run_in_order(tmp_path, monkeypatch, error, held):
    packet_dir = tmp_path/'base/private/page-001'
    (packet_dir/'native-cad-v5').mkdir(parents=True)
    source = tmp_path/'scan.png'
    Image.fromarray(np.full((20, 20), 255, np.uint8)).save(source)
    Image.fromarray(np.zeros((20, 20), np.uint8)).save(packet_dir/'native-cad-v5/geometry-base-ownership.png')
    (packet_dir/'native-cad-v5/geometry-base-objects.json').write_text('{}', encoding='utf8')
    original = tmp_path/'original.dxf'
    doc = ezdxf.new('R2010'); doc.units = 0
    doc.modelspace().add_line((1, 2), (3, 4)); doc.saveas(original)
    original_bytes = original.read_bytes()
    packet = dict(gray=np.full((20, 20), 255, np.uint8), roles=np.zeros((20, 20), np.uint8), geometry=[])
    annotations = dict(lines=[], heads=[], binding={})
    monkeypatch.setattr(composition, 'load_inputs', lambda *args: (packet, np.zeros((20, 20), bool), annotations, {}, {}))
    monkeypatch.setattr(composition, 'cache_relative', lambda root: '.')
    events = []
    def text(*args):
        events.append('text')
        raise error
    def propose(packet, annotations, doc):
        events.append('arc')
        assert len(doc.modelspace()) == 1
        return {'operations': [{}]}
    def apply(doc, gray, result):
        doc.modelspace().add_arc((5, 5), 2, 0, 60)
        return {'ledger': [{}]}
    def axes(source, target, *args, **kwargs):
        events.append('axes')
        candidate = ezdxf.readfile(source)
        assert len(candidate.modelspace().query('ARC')) == 1
        candidate.modelspace().add_line((5, 1), (5, 9))
        candidate.saveas(target)
        return {'axis_crossing': {'accepted': ['axis']}}
    monkeypatch.setattr(composition, 'publish_file', text)
    monkeypatch.setattr(composition, 'propose_arcs', propose)
    monkeypatch.setattr(composition, 'apply_arcs', apply)
    monkeypatch.setattr(composition, 'export_axes', axes)
    binding = dict(sha256='f'*64, definition={'postprocess': deepcopy(composition.POLICY)})
    output = tmp_path/'candidate/final.dxf'
    if not held:
        with pytest.raises(type(error)) as raised:
            composition.apply_page(original, output, packet_dir, source, binding)
        assert raised.value is error
        assert events == ['text'] and not output.exists()
        assert original.read_bytes() == original_bytes
        return
    receipt = composition.apply_page(original, output, packet_dir, source, binding)
    assert events == ['text', 'arc', 'axes']
    assert receipt['components'][0]['result']['status'] == 'HOLD'
    assert receipt['components'][0]['result']['reason'] == str(error)
    assert receipt['statistics']['whole_CENTER_added'] == receipt['statistics']['ARC_pair_joins'] == 1
    assert receipt['statistics']['visible_TEXT_added'] == 0
    assert receipt['recognition_gain'] and receipt['baseline_unchanged']
    assert original.read_bytes() == original_bytes
    assert len(ezdxf.readfile(output).modelspace()) == 3
    with pytest.raises(ValueError, match='New independent'):
        composition.apply_page(original, output, packet_dir, source, binding)


def test_changed_component_policy_fails_before_reading_source(tmp_path):
    with pytest.raises(ValueError, match='policy differs'):
        composition.apply_page(tmp_path/'base.dxf', tmp_path/'new.dxf', tmp_path/'packet',
                               tmp_path/'source.png', {'definition': {'postprocess': {}}})


def test_refresh_preserves_annotation_identity_and_reports_actual_text_and_pixels(tmp_path, monkeypatch):
    from cad_recovery import unified_pipeline_v6 as pipeline
    from cad_recovery.native_annotation_export_v1 import APPID, attach
    def save(name, value):
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value),encoding='utf8')
    doc=ezdxf.new('R2010');doc.units=0;doc.appids.new(APPID)
    text=doc.modelspace().add_text('360',dxfattribs={'height':1})
    proof=dict(id='ocr-text/line1',ocr_line_id='line1',raw='360',visible=True,reason=None)
    attach(text,proof);doc.saveas(tmp_path/'page.dxf')
    old={**proof,'visible':False,'reason':'old guard','handle':text.dxf.handle,'type':'TEXT','ledger_only':'keep'}
    save('annotations.json',dict(annotations=[old],source_pixels=10,geometry_replaced_pixels=6,
        annotation_replaced_pixels=2,residual_pixels=2,visible_text_count=0,review_text_count=1))
    component=dict(components=[dict(name='text',result=dict(written=True,accepted=[{'ocr_line_id':'line1'}]))],
                   statistics=dict(annotation_pixels_transferred=1,visible_TEXT_added=1))
    save('private/component.json',component)
    artifacts=dict(dxf='page.dxf',dxf_preview='preview.png',demo_export='demo.json',native_annotations='annotations.json')
    page=dict(artifacts=artifacts,demo_export=dict(visible_text_count=0,review_text_count=1,
               annotation_replaced_pixels=2,residual_pixels=2))
    receipt=dict(diagnostic_original={'path':'private/original.dxf'},postprocess_receipt={'path':'private/component.json'})
    monkeypatch.setattr(pipeline,'render_review_dxf',lambda path,target: target.write_bytes(b'preview'))
    pipeline._refresh(tmp_path,page,receipt)
    annotations=json.loads((tmp_path/'annotations.json').read_text('utf8'))
    summary=json.loads((tmp_path/'demo.json').read_text('utf8'))
    assert annotations['annotations'][0] == {**old,**proof}
    assert annotations['annotations'][0]['handle']==text.dxf.handle
    assert annotations['annotations'][0]['type']=='TEXT'
    for key, value in dict(visible_text_count=1,review_text_count=0,annotation_replaced_pixels=3,residual_pixels=1).items():
        assert annotations[key]==summary[key]==value
    assert page['demo_export']==summary
