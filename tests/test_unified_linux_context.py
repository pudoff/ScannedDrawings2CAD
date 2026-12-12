"""Linux context accepts an explicit release pin and rejects mismatched bytes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

PATH=Path(__file__).resolve().parents[1]/'infra/scripts/build/build_unified_linux_context_v1.py'
spec=importlib.util.spec_from_file_location('linux_context_under_test',PATH)
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)


@pytest.fixture
def source(tmp_path):
    root=tmp_path/'source';file=root/'src/engine.py';file.parent.mkdir(parents=True);file.write_bytes(b'VALUE=1\n')
    index=dict(files=[dict(path='src/engine.py',kind='source',size_bytes=file.stat().st_size,sha256=builder.sha(file))])
    target=root/'runtime/compact/index.json';target.parent.mkdir(parents=True);target.write_text(json.dumps(index))
    for name in ['src/cad_recovery/compact_trust_v1.py','unified-runtime-distribution.json','requirements.runtime.lock']:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture\n')
    return root,builder.sha(target)


def test_context_pins_new_release_and_exact_deployment_adapters(source,tmp_path):
    root,checksum=source;output=tmp_path/'context'
    builder.prepare(root,output,expected_index_sha=checksum)
    assert (output/'payload/src/engine.py').read_bytes()==(root/'src/engine.py').read_bytes()
    pin=json.loads((output/'payload/linux-source-pin.json').read_text())
    assert pin['index_sha256']==checksum
    assert all(builder.sha(output/'payload'/name)==value for name,value in pin['adapter_files'].items())


@pytest.mark.parametrize('which',['default_old_pin','wrong_explicit_pin','changed_source'])
def test_context_never_blesses_a_different_release_or_changed_source(source,tmp_path,which):
    root,checksum=source
    if which=='changed_source':(root/'src/engine.py').write_bytes(b'VALUE=2\n')
    options={} if which=='default_old_pin' else dict(expected_index_sha='0'*64 if which=='wrong_explicit_pin' else checksum)
    with pytest.raises(ValueError):builder.prepare(root,tmp_path/'rejected',**options)
    assert (root/'src/engine.py').read_bytes()==(b'VALUE=2\n' if which=='changed_source' else b'VALUE=1\n')
