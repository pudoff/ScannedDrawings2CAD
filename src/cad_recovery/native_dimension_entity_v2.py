"""Versioned native entity factory, including explicit projected-linear axis.

Other render/provenance rules are frozen from native_annotation_export_v1.
"""
from copy import deepcopy
import math
import numpy as np
from .native_annotation_export_v1 import STYLE,attach
from .exporter_v2 import dimension_display_text


def dimension(doc,row,height,annotations):
    point = lambda p:(float(p[0]),height-1-float(p[1]))
    p = np.asarray(row['points_px'],float); placement = point(row['placement_px'])
    heads = {h['id']:h for h in annotations['heads']}
    sizes = [np.linalg.norm(np.asarray(heads[i]['polygon_px'][1:],float).mean(0)-heads[i]['tip_px'])
             for i in row.get('head_ids',[])]
    span = float(np.linalg.norm(p[1]-p[0])); text_height = float(row.get('text_height_px',max(3.,min(16.,span*.08))))
    arrow = float(np.median(sizes)) if sizes else max(2.,text_height*.8)
    style = {'dimlfac':1.,'dimscale':1.,'dimtxt':text_height,'dimasz':arrow,'dimdec':2,
        'dimtxsty':STYLE,'dimlwd':13,'dimlwe':13,'dimpost':'<> px','dimclrd':0,'dimclre':0,'dimclrt':0,
        'dimblk':'','dimsah':0}
    attrs = {'layer':'DIMENSIONS_DRAFT','color':256,'lineweight':-1}
    model = doc.modelspace(); kind = row['kind']
    if kind=='leader':
        entity = model.add_leader([point(q) for q in p],override=style,dxfattribs=attrs)
        native = None
    elif kind in ('linear','aligned'):
        delta = p[1]-p[0]; angle = row.get('axis_angle_deg_cad',-math.degrees(math.atan2(delta[1],delta[0])))
        native = model.add_linear_dim(base=placement,p1=point(p[0]),p2=point(p[1]),angle=angle,override=style,dxfattribs=attrs)
        if kind=='aligned': native.dimension.dxf.dimtype = (native.dimension.dxf.dimtype&~7)|1
    elif kind in ('radius','diameter'):
        create = model.add_radius_dim if kind=='radius' else model.add_diameter_dim
        native = create(center=point(p[0]),mpoint=point(p[1]),override=style,dxfattribs=attrs)
        native.user_location_override(placement)
    else:
        style['dimpost'] = '<>'
        native = model.add_angular_dim_3p(base=placement,center=point(p[0]),p1=point(p[2]),p2=point(p[1]),
            override=style,dxfattribs=attrs)
    if native is not None: native.render(); entity = native.dimension
    record = {**deepcopy(row),'id':'dimension/'+row['id'],'binding':deepcopy(annotations['binding']),
        'observed_texts':[{'ocr_line_id':i,'raw':next(r['raw'] for r in annotations['lines'] if r['id']==i)}
                          for i in row.get('ocr_line_ids',[])],
        'computed_display':dimension_display_text(entity) if native is not None else None,
        'native_measurement':float(entity.get_measurement()) if native is not None else None,
        'physical_scale_confirmed':False,'CAD_associative_to_contour':False}
    attach(entity,record); return entity,record

