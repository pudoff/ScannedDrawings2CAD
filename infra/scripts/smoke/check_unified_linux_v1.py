"""Run inside the Linux image through stdin, with the pinned font mounted.

No files, DB rows or inference are created. Exercise real ezdxf serialization;
the guard must accept the same Double and reject a genuine numeric change.
"""
import io
import json
import sys

sys.path[:0]=['/app/src','/app/scripts','/app/runtime/algorithm-deps']
from cad_recovery.compact_runtime_v1 import activate
activate()
import ezdxf
from cad_recovery.native_annotation_export_v1 import snapshot
from cad_recovery.part_admission_v1 import object_sha
from ezdxf.fonts import fonts

doc=ezdxf.new('R2013')
entity=doc.modelspace().add_text('8',dxfattribs={'height':16,'width':1.0})
before=snapshot(entity)
stream=io.StringIO();doc.write(stream)
after=ezdxf.read(io.StringIO(stream.getvalue())).modelspace().query('TEXT').first
if object_sha(before)!=object_sha(snapshot(after)):
    raise AssertionError('The same DXF Double changed during serialization')
after.dxf.width=1.0000000001
if object_sha(before)==object_sha(snapshot(after)):
    raise AssertionError('A genuine Double change escaped the guard')
print(json.dumps(dict(status='PASS',default_Double_roundtrip_equal=True,
    real_width_change_rejected=True,pinned_Cambria_discoverable=fonts.font_manager.has_font('cambria.ttc'))))
