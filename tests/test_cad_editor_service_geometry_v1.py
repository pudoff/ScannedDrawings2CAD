"""V36 native editor compatibility, independent from numerical C12 processing."""
import io
import json
from pathlib import Path
import subprocess
import sys

import ezdxf
import pytest

from cad_recovery import cad_editor_geometry_v1 as geometry
from cad_recovery import cad_editor_learning_v1 as learning
from cad_recovery.cad_editor_service_geometry_v1 import install


@pytest.mark.parametrize('newline', ['\n', '\r\n', '\r'])
def test_native_editor_decodes_newlines_without_losing_entities_units_or_handles(newline):
    doc = ezdxf.new('R2010', setup=True)
    doc.units = 4
    space = doc.modelspace()
    space.add_line((1,2),(30,2))
    space.add_arc((5,5),4,10,150)
    space.add_circle((15,15),3)
    space.add_text('Деталь ⌀20')
    space.add_spline([(0,0),(2,3),(5,5),(8,1)])
    space.add_linear_dim(base=(0,10),p1=(0,0),p2=(20,0),text='<>').render()
    stream = io.StringIO()
    doc.write(stream)
    payload = stream.getvalue().replace('\n',newline).encode('utf-8')
    expected = [(e.dxftype(),e.dxf.handle) for e in space]
    decoder = install()
    assert install() is decoder
    assert learning.read_dxf is decoder
    parsed = geometry.read_dxf(payload)
    assert parsed.units == 4
    assert [(e.dxftype(),e.dxf.handle) for e in parsed.modelspace()] == expected
    assert set(e.dxftype() for e in parsed.modelspace()) == {'LINE','ARC','CIRCLE','TEXT','SPLINE','DIMENSION'}
    assert not parsed.audit().errors
    dim, = parsed.modelspace().query('DIMENSION')
    assert dim.get_measurement() == 20
    assert dim.get_geometry_block() is not None


def test_original_byte_limit_is_checked_before_normalization(monkeypatch):
    install()
    monkeypatch.setattr(geometry,'DXF_LIMIT',4)
    with pytest.raises(OverflowError):
        geometry.read_dxf(b'\r\n\r\n\r\n')


def test_invalid_utf8_is_still_rejected():
    install()
    with pytest.raises(UnicodeDecodeError):
        geometry.read_dxf(b'\xff\r\n')


def test_service_patch_is_not_inherited_by_fresh_isolated_numerical_process():
    install()
    work = Path(__file__).resolve().parents[1]
    paths = [str(work / 'src')]
    for package in ('ezdxf', 'numpy', 'fontTools', 'PIL'):
        module = __import__(package)
        parent = str(Path(module.__file__).resolve().parent.parent)
        if parent not in paths:
            paths.append(parent)
    script = ('import sys,json; sys.path[:0]=' + repr(paths) + '; '
              'from cad_recovery import cad_editor_geometry_v1 as g; '
              'assert not getattr(g.read_dxf,"_cad_service_universal_newlines",False); '
              'assert "cad_recovery.cad_editor_service_geometry_v1" not in sys.modules; '
              'print(json.dumps({"service_adapter_absent":True,"decoder":g.read_dxf.__module__}))')
    result = subprocess.run([sys.executable,'-I','-S','-B','-c',script], check=True,
                            capture_output=True,text=True,timeout=30)
    assert json.loads(result.stdout)['service_adapter_absent'] is True
