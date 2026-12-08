"""Bounded postprocessor for an existing native DXF and its bound source packet."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import ezdxf
from ezdxf.lldxf.tagwriter import TagCollector
import numpy as np

from .cad_axis_crossing_v1 import apply
from .cad_axis_pattern_v4 import _edges, _members_points
from .cad_axis_contract_v1 import audit_entities
from .cad_line_export_v3 import _record
from .cad_object_export_v2 import APPID, _provenance, read_provenance
from .grid_role_revision_v1 import sha
from .part_admission_v1 import object_sha


def _entity_tags(entity):
    return repr(TagCollector.dxftags(entity))


def _objects(doc, gray, geometry):
    lookup = {g['id']: g for g in geometry}
    result = []
    source_sha = sha(gray)
    for entity in doc.modelspace():
        if not entity.has_xdata(APPID):
            continue
        layer = doc.layers.get(entity.dxf.layer)
        if entity.dxf.get('invisible', 0) or layer.is_off() or layer.is_frozen():
            continue
        proof = read_provenance(entity)
        if proof['source_sha256'] != source_sha:
            raise ValueError('Native DXF and crossing packet belong to different sources')
        if not proof.get('source_members'):
            continue
        points = _members_points(proof['source_members'], lookup)
        obj = dict(proof, id=proof['object_id'], support_points=points.tolist(),
                   handle=entity.dxf.handle, layer=entity.dxf.layer, closed=False)
        if entity.dxftype() == 'LINE':
            obj['points_px'] = [[float(p[0]), gray.shape[0]-1-float(p[1])]
                                for p in (entity.dxf.start, entity.dxf.end)]
        elif entity.dxftype() == 'LWPOLYLINE':
            obj['points_px'] = [[float(p[0]), gray.shape[0]-1-float(p[1])]
                                for p in entity.get_points('xy')]
            obj['closed'] = entity.closed
        result.append(obj)
    return result


def export(source, target, gray, roles, geometry, heads=(), *, protected=None, text_protection=None):
    """Return a new file; keep every unrelated entity and annotation unchanged.

    This receiver claims only already exported LINE source intervals. Therefore
    all existing HATCH/SOLID residuals and source references remain untouched.
    It does not rerun or alter the frozen primitive/annotation pipeline.
    """
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or target.exists():
        raise FileExistsError('Crossing receiver requires a fresh output file')
    doc = ezdxf.readfile(source)
    if doc.units != 0:
        raise ValueError('Crossing receiver requires working-pixel native DXF')
    objects = _objects(doc, gray, geometry)
    assembly = dict(objects=objects, source_sha256=sha(gray), search_complete=True)
    result = apply(assembly, gray, roles, geometry, heads,
                   protected=protected, text_protection=text_protection)
    output_ids = {o['id'] for o in result['objects']}
    original_ids = {o['id'] for o in objects}
    removed = [o for o in objects if o['id'] not in output_ids]
    additions = [o for o in result['objects'] if o['id'] not in original_ids]
    if any(o['kind'] != 'line' or o.get('axis_pattern_evidence') for o in removed):
        raise ValueError('Crossing receiver attempted to replace an unrelated object')
    remove_handles = {o['handle'] for o in removed}
    preserved = {e.dxf.handle: _entity_tags(e) for e in doc.modelspace() if e.dxf.handle not in remove_handles}
    old_dimensions = [(e.dxf.handle, e.dxf.text, e.dxf.dimtype) for e in doc.modelspace().query('DIMENSION')]
    old_axes = [read_provenance(e)['object_id'] for e in doc.modelspace()
                if e.has_xdata(APPID) and read_provenance(e).get('axis_pattern_evidence')]
    for obj in removed:
        doc.modelspace().delete_entity(doc.entitydb[obj['handle']])
    point = lambda p: (float(p[0]), gray.shape[0]-1-float(p[1]))
    added_rows = []
    for obj in additions:
        if obj['kind'] != 'line':
            raise ValueError('Crossing receiver can emit only LINE objects')
        pattern = obj.get('linetype_pattern_px')
        if obj.get('axis_pattern_evidence'):
            token = object_sha(pattern)[:8]
            layer = 'AXES_PATTERN_DRAFT_'+token
            linetype = 'CENTER_PATTERN_'+token
            if linetype not in doc.linetypes:
                doc.linetypes.new(linetype, dxfattribs=dict(description='Source-measured dash-gap-dot-gap',
                                                          pattern=[sum(map(abs, pattern)), *pattern]))
            if layer not in doc.layers:
                doc.layers.new(layer, dxfattribs=dict(color=7, lineweight=13, linetype=linetype))
        else:
            layer = obj['layer']
        entity = doc.modelspace().add_line(*map(point, obj['points_px']),
            dxfattribs=dict(layer=layer, linetype='BYLAYER', ltscale=1., color=256, lineweight=-1))
        proof = _provenance(entity, obj, sha(gray))
        if obj.get('axis_pattern_evidence'):
            proof.update(axis_pattern_evidence=obj['axis_pattern_evidence'], linetype_pattern_px=pattern,
                         status=obj['status'], semantic_ownership_confirmed=False)
            _record(entity, proof)
        added_rows.append(dict(object_id=obj['id'], handle=entity.dxf.handle, layer=layer,
                               points_px=obj['points_px'], source_members=obj['source_members']))
    doc.saveas(target)
    again = ezdxf.readfile(target)
    audit = again.audit()
    if audit.errors or audit.fixes:
        raise ValueError('Crossing DXF failed audit')
    for handle, tags in preserved.items():
        if _entity_tags(again.entitydb[handle]) != tags:
            raise ValueError('Crossing DXF changed an unrelated entity')
    readback = _objects(again, gray, geometry)
    if _edges(readback) != _edges(objects):
        raise ValueError('Crossing DXF changed source edge partition on readback')
    if old_dimensions != [(e.dxf.handle, e.dxf.text, e.dxf.dimtype) for e in again.modelspace().query('DIMENSION')]:
        raise ValueError('Crossing DXF changed native dimensions')
    axes = audit_entities(again, gray, expected_ids=old_axes+result['axis_crossing']['accepted'])
    receipt = dict(schema_version='cad-axis-crossing-export/1.0', source_dxf_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   output_dxf_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), gray_sha256=sha(gray),
                   axis_crossing=result['axis_crossing'], whole_CENTER_readback=axes,
                   added=added_rows, replaced_object_ids=[o['id'] for o in removed],
                   preserved_entity_count=len(preserved), unrelated_entity_tags_exact=True,
                   source_edges_exact=True, dimensions_unchanged=True, existing_axes_unchanged=True,
                   residual_entities_unchanged=True, audit_errors=0, audit_fixes=0,
                   modelspace_counts=dict(Counter(e.dxftype() for e in again.modelspace())))
    target.with_suffix('.axes.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    return receipt
