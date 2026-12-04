"""V36 service-only compatibility for native DXF newline conventions.

The immutable numerical child does not import this module. The retained editor
uses StringIO's default newline mode, which can hide the ENTITIES section of a
CRLF DXF. Normalize only line terminators before that existing UTF-8 decoder.
"""
import sys


def install():
    from . import cad_editor_geometry_v1 as geometry

    if not getattr(geometry.read_dxf, '_cad_service_universal_newlines', False):
        original = geometry.read_dxf

        def read_dxf(data):
            # Enforce the original input limit before CRLF normalization can
            # shorten it; do not broaden the editor's size or encoding policy.
            if len(data) > geometry.DXF_LIMIT:
                raise OverflowError('DXF слишком велик для редактора.')
            return original(data.replace(b'\r\n', b'\n').replace(b'\r', b'\n'))

        read_dxf._cad_service_universal_newlines = True
        geometry.read_dxf = read_dxf

    # learning imports the decoder by value. Update an already-loaded module;
    # a later normal import automatically receives the corrected decoder.
    learning = sys.modules.get(__package__ + '.cad_editor_learning_v1')
    if learning is not None:
        learning.read_dxf = geometry.read_dxf
    return geometry.read_dxf
