from copy import deepcopy
import json

import ezdxf
import numpy as np
from PIL import Image
import pytest

from cad_recovery import defense_postprocess_v1 as composition
from cad_recovery import unified_service_profile_v1 as service
from cad_recovery.unified_contract_v6 import ProcessingOptions, NAME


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


def test_component_hold_retains_baseline_and_later_components_run_in_order(tmp_path, monkeypatch):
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
        raise ValueError('unsupported source ownership')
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
    receipt = composition.apply_page(original, output, packet_dir, source, binding)
    assert events == ['text', 'arc', 'axes']
    assert receipt['components'][0]['result']['status'] == 'HOLD'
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
