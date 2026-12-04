"""V36 package metadata agrees with its explicitly admitted service contract."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import test_unified_runtime_build_v1 as base
from test_unified_runtime_build_v1 import source_package
from cad_recovery import unified_release_runtime_v1 as release


@pytest.fixture
def service_builder(monkeypatch):
    monkeypatch.setitem(sys.modules, 'build_unified_runtime_v1', base.builder)
    path = Path(__file__).resolve().parents[1]/'scripts/build_unified_service_v1.py'
    spec = importlib.util.spec_from_file_location('unified_service_builder_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def activate_contract(state, **overrides):
    value = base.builder.read(state.root/base.builder.CONTRACT)
    value['service'] = dict(version='V36', integration_state='wired_M5_pending_M6', Web_connected=True) | overrides
    base.write(state.root/base.builder.CONTRACT, value)
    base.recipe(state)


def test_v36_build_is_reproducible_and_pins_truthful_service_metadata(source_package, service_builder, monkeypatch):
    state = source_package
    activate_contract(state)
    before = base.tree(state.root)
    producers = []
    original = release.verify_source
    def observe(root, index):
        producers.append(index['producer'])
        return original(root, index)
    monkeypatch.setattr(release, 'verify_source', observe)
    a, b = state.tmp/'service-A', state.tmp/'service-B'
    one = service_builder.build_service(state.root, a)
    two = service_builder.build_service(state.root, b)
    assert base.tree(a) == base.tree(b)
    assert base.tree(state.root) == before
    assert one['runtime_index_sha256'] == two['runtime_index_sha256']
    distribution, index, contract = release.load_distribution(a)
    assert distribution['Web_connected'] is index['policy']['Web_connected'] is contract['service']['Web_connected'] is True
    assert distribution['quality_admitted'] is False
    assert index['unified_release']['service_entrypoint'] == 'scripts/start_profiles_v36.py'
    assert one['numerical_profile_sha256'] == base.PROFILE_SHA
    assert producers == ['build_unified_runtime_v1/1.0', 'build_unified_service_v1/1.0']*2


@pytest.mark.parametrize('override', [dict(version='V35'), dict(integration_state='pending_M5'),
    dict(Web_connected=False), dict(Web_connected=1)])
def test_unqualified_service_contract_fails_before_creating_package(source_package, service_builder, monkeypatch, override):
    state = source_package
    activate_contract(state, **override)
    output = state.tmp/'not-created'
    monkeypatch.setattr(service_builder, 'build', lambda *args: pytest.fail('must validate V36 before calling base builder'))
    with pytest.raises(ValueError, match='pinned V36'):
        service_builder.build_service(state.root, output)
    assert not output.exists()


def test_actual_isolated_cli_builds_from_its_own_sibling_sources(source_package):
    state = source_package
    checkout = Path(__file__).resolve().parents[1]
    names = ('scripts/build_unified_service_v1.py', 'scripts/build_unified_runtime_v1.py',
             'src/cad_recovery/compact_runtime_v1.py', 'src/cad_recovery/unified_release_runtime_v1.py')
    for name in names:
        target = state.root/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((checkout/name).read_bytes())
    state.sources.extend(names)
    activate_contract(state)
    output = state.tmp/'isolated-cli-package'
    environment = dict(os.environ, PYTHONPATH='unavailable-foreign-checkout', PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-I', '-S', '-B', str(state.root/'scripts/build_unified_service_v1.py'),
               '--output', str(output)]
    result = subprocess.run(command, cwd=state.tmp, env=environment, capture_output=True,
                            text=True, encoding='utf-8', timeout=60, check=True)
    proof = json.loads(result.stdout)
    assert proof['numerical_profile_sha256'] == base.PROFILE_SHA
    distribution, index, contract = release.load_distribution(output)
    assert distribution['Web_connected'] is index['policy']['Web_connected'] is contract['service']['Web_connected'] is True
