"""Finite source-only head/shaft/extension/anchor/text relation producer.

No reference dimensions, scale, filename or expected reading. Intentional gaps
between an extension and its measured contour are explicit extrapolations, not
new source pixels. This producer never erases ink or confirms physical values.
"""
from collections import Counter
from itertools import combinations
import math
import re
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .grid_role_revision_v1 import sha
from .part_admission_v1 import object_sha

POLICY=dict(version='paired-linear-relations/1.0',maximum_heads=128,maximum_geometry=20000,
    maximum_support_points=1500000,maximum_local_anchor_points=4096,maximum_foot_options=64,
    minimum_direction_dot=.98,source_distance_px=2.,minimum_shaft_visibility=.95,
    maximum_extension_gap_arrow_lengths=.5,minimum_head_ink=.7,
    maximum_text_offset_heights=1.5,maximum_gap_cluster_diameter_px=2.,
    known_body_roles=[2,3,255],known_anchor_roles=[1,255],
    new_roles=0,source_pixels_modified=False,OCR_values_used_for_geometry=False,
    physical_units_confirmed=False,CAD_associative_to_contour=False,Web_admitted=False)
NUMERIC=re.compile(r'[0-9]+(?:[.,][0-9]+)?(?:[a-zA-Z]{1,2}[0-9]{1,2})?\*?')


def unit(v):
    v=np.asarray(v,float);n=np.linalg.norm(v)
    if v.shape!=(2,) or not np.isfinite(v).all() or n<1e-9:raise ValueError('Nondegenerate finite direction required')
    return v/n


def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def clusters(options):
    groups=[]
    for row in sorted(options,key=lambda r:(*r['point_px'],r['anchor_id'])):
        point=np.asarray(row['point_px'])
        matching=[g for g in groups if all(
            np.linalg.norm(point-r['point_px'])<=POLICY['maximum_gap_cluster_diameter_px']
            and (row['anchor_id']==r['anchor_id'] or np.linalg.norm(point-r['point_px'])<=1e-6) for r in g)]
        if len(matching)>1:return [] # Do not silently bridge two nearby contacts.
        if matching:matching[0].append(row)
        else:groups.append([row])
    return groups


def produce(packet,annotations):
    gray,roles=packet['gray'],packet['roles'];geometry=packet['geometry'];heads=annotations['heads']
    if gray.dtype!=np.uint8 or gray.ndim!=2 or gray.size>4000000 or roles.shape!=gray.shape:
        raise ValueError('Aligned bounded working raster required')
    if annotations['binding']['source_pixel_sha256']!=sha(gray):raise ValueError('Foreign OCR source')
    if len(heads)>POLICY['maximum_heads'] or len(geometry)>POLICY['maximum_geometry']:raise ValueError('Relation input budget exceeded')
    if len({g['id'] for g in geometry})!=len(geometry) or len({h['id'] for h in heads})!=len(heads):raise ValueError('Unique observations required')
    support=[np.asarray(g['support_points'],float) for g in geometry]
    if any(q.ndim!=2 or q.shape[1]!=2 or not len(q) or not np.isfinite(q).all() for q in support):raise ValueError('Finite observed source points required')
    count=sum(map(len,support))
    if count>POLICY['maximum_support_points']:raise ValueError('Source support budget exceeded')
    if not support:return dict(policy=POLICY,complete=True,relations=[],decisions=[],assigned_head_pairs=0,source_sha256=sha(gray))
    points=np.concatenate(support);owners=np.repeat(np.arange(len(geometry)),list(map(len,support)))
    tree=cKDTree(points);_,raw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU);ink=raw>0
    near_ink=cv2.dilate(ink.astype('uint8'),np.ones((3,3),np.uint8))
    tolerance=POLICY['source_distance_px'];cos=POLICY['minimum_direction_dot'];lines={}
    for i,(g,q) in enumerate(zip(geometry,support)):
        if g['kind']!='line' or len(q)<2:continue
        v=q[-1]-q[0]
        if np.linalg.norm(v)<1:continue
        u=unit(v)
        if np.max(np.abs(cross(q-q[0],u)))>tolerance:continue
        xy=np.rint(q).astype(int)
        if (xy<0).any() or (xy[:,0]>=gray.shape[1]).any() or (xy[:,1]>=gray.shape[0]).any():raise ValueError('Source point outside raster')
        body_ok=np.isin(roles[xy[:,1],xy[:,0]],POLICY['known_body_roles']).all()
        lines[i]=dict(u=u,ends=q[[0,-1]],body_ok=bool(body_ok))
    head_data={};head_rejections=[]
    for head in heads:
        tip=np.asarray(head['tip_px'],float);poly=np.asarray(head['polygon_px'],float)
        if poly.shape!=(3,2) or not np.isfinite(poly).all():raise ValueError('Observed triangular head required')
        if (poly<0).any() or (poly[:,0]>=gray.shape[1]).any() or (poly[:,1]>=gray.shape[0]).any():raise ValueError('Head outside source')
        area=np.zeros_like(gray);cv2.fillPoly(area,[np.rint(poly).astype(np.int32)],1)
        if not area.any() or np.mean(ink[area>0])<POLICY['minimum_head_ink']:
            head_rejections.append(dict(id=head['id'],reason='source_head_ink_insufficient'));continue
        near={int(owners[j]) for j in tree.query_ball_point(tip,tolerance)}
        length=float(np.linalg.norm(poly[1:].mean(0)-tip))
        head_data[head['id']]=dict(row=head,tip=tip,u=unit(head['direction']),length=length,near=near)
    decisions=[];pending=[];limited=False
    def foot_options(head,axis,shaft_ids):
        options=[]
        for i in sorted(head['near']&lines.keys()):
            line=lines[i]
            if not line['body_ok'] or abs(np.dot(line['u'],axis))>math.sqrt(1-cos*cos):continue
            for far in line['ends']:
                distance=float(np.linalg.norm(far-head['tip']))
                if distance<head['length']:continue
                direction=unit(far-head['tip']);gap=max(tolerance,POLICY['maximum_extension_gap_arrow_lengths']*head['length'])
                nearby=tree.query_ball_point(far,gap+tolerance)
                if len(nearby)>POLICY['maximum_local_anchor_points']:raise OverflowError('local_anchor_budget')
                other_ids=sorted({int(owners[j]) for j in nearby}-{i}-set(shaft_ids))
                for other in other_ids:
                    q=support[other]
                    if len(q)<2:continue
                    a,b=q[:-1],q[1:];delta=b-a;den=cross(delta,direction)
                    valid=(np.abs(den)>1e-9)&np.all(np.minimum(a,b)<=far+gap+tolerance,axis=1)&np.all(np.maximum(a,b)>=far-gap-tolerance,axis=1)
                    indices=np.flatnonzero(valid)
                    for j in indices:
                        length2=np.linalg.norm(delta[j])
                        if length2<1e-9 or abs(np.dot(unit(delta[j]),direction))>cos:continue
                        parameter=float(cross(far-a[j],direction)/den[j])
                        if not -tolerance/length2<=parameter<=1+tolerance/length2:continue
                        point=a[j]+parameter*delta[j];signed=float(np.dot(point-far,direction))
                        if not -tolerance<=signed<=gap or np.linalg.norm(point-far)>gap+tolerance:continue
                        if np.linalg.norm(q-point,axis=1).min()>tolerance:continue
                        x,y=np.rint(point).astype(int)
                        if not 0<=x<gray.shape[1] or not 0<=y<gray.shape[0]:continue
                        if int(roles[y,x]) not in POLICY['known_anchor_roles']:continue
                        options.append(dict(point_px=point.tolist(),extension_id=geometry[i]['id'],
                            anchor_id=geometry[other]['id'],observed_extension_endpoint_px=far.tolist(),
                            unobserved_extension_gap_px=max(0.,signed),gap_limit_px=gap,
                            gap_is_not_new_source_support=True))
                        if len(options)>POLICY['maximum_foot_options']:raise OverflowError('foot_options_budget')
        return options
    for a,b in combinations(sorted(head_data),2):
        left,right=head_data[a],head_data[b];delta=right['tip']-left['tip'];length=np.linalg.norm(delta)
        row=dict(head_ids=[a,b],status='rejected',reason=None);decisions.append(row)
        if length<1:row['reason']='coincident_heads';continue
        axis=delta/length
        if np.dot(left['u'],right['u'])>-cos or min(abs(np.dot(left['u'],axis)),abs(np.dot(right['u'],axis)))<cos:
            row['reason']='heads_not_opposed_collinear';continue
        shaft=[]
        for i,data in lines.items():
            if not data['body_ok'] or abs(np.dot(data['u'],axis))<cos:continue
            q=support[i];t=(q-left['tip'])@axis
            if t.max()<0 or t.min()>length or t.min()<-tolerance or t.max()>length+tolerance:continue
            if np.max(np.abs(cross(q-left['tip'],axis)))<=tolerance:shaft.append(i)
        if not shaft:row['reason']='whole_source_shaft_missing';continue
        samples=left['tip']+np.linspace(0,length,max(2,int(math.ceil(length))+1))[:,None]*axis
        xy=np.rint(samples).astype(int)
        visibility=float(np.mean(near_ink[xy[:,1],xy[:,0]]))
        if visibility<POLICY['minimum_shaft_visibility']:row.update(reason='shaft_source_visibility_insufficient',visibility=visibility);continue
        try:options=[foot_options(h,axis,shaft) for h in (left,right)]
        except OverflowError as error:limited=True;row['reason']=str(error);continue
        groups=[clusters(q) for q in options]
        row['foot_options']=options
        if any(len(g)!=1 for g in groups):row['reason']='source_foot_missing_or_ambiguous';continue
        if any(len({r['extension_id'] for r in g[0]})!=1 for g in groups):
            row['reason']='competing_extension_sources';continue
        feet=np.array([np.mean([r['point_px'] for r in g[0]],axis=0) for g in groups])
        if np.linalg.norm(feet[1]-feet[0])<1:row['reason']='coincident_measurement_anchors';continue
        if any(abs(np.dot(h['tip']-p,axis))>tolerance for h,p in zip((left,right),feet)):
            row['reason']='extension_not_normal_to_carrier';continue
        text=[]
        for line in annotations['lines']:
            if not NUMERIC.fullmatch(line['raw'].strip()):continue
            p=np.asarray(line['polygon_px'],float);u=unit(p[1]-p[0]);height=np.linalg.norm(p[3]-p[0]);center=p.mean(0)
            t=float(np.dot(center-left['tip'],axis));offset=abs(float(cross(center-left['tip'],axis)))
            if abs(np.dot(u,axis))>=cos and -height<=t<=length+height and offset<=POLICY['maximum_text_offset_heights']*height:
                text.append(line)
        if len(text)!=1:row['reason']='numeric_OCR_missing_or_competing';row['text_ids']=[l['id'] for l in text];continue
        span=feet[1]-feet[0]
        aligned=abs(float(cross(span,axis)))<=tolerance
        kind='linear' if max(abs(axis))>=cos or not aligned else 'aligned'
        extensions=sorted({r['extension_id'] for g in groups for r in g[0]})
        anchors=sorted({r['anchor_id'] for g in groups for r in g[0]})
        sources=sorted({geometry[i]['id'] for i in shaft}|set(extensions))
        if set(anchors)&set(sources):row['reason']='anchor_is_annotation_source';continue
        relation=dict(kind=kind,points_px=feet.tolist(),placement_px=((left['tip']+right['tip'])/2).tolist(),
            axis_angle_deg_cad=float(-np.degrees(np.arctan2(axis[1],axis[0]))),
            head_ids=[a,b],ocr_line_ids=[text[0]['id']],observed_raw=text[0]['raw'],
            shaft_source_ids=[geometry[i]['id'] for i in shaft],extension_source_ids=extensions,
            source_candidate_ids=sources,anchor_source_candidate_ids=anchors,
            named_bindings=[dict(point_index=j,head_id=h,options=g[0]) for j,(h,g) in enumerate(zip((a,b),groups))],
            shaft_visibility=visibility,source_pixel_sha256=sha(gray),units='working_pixels_unitless',
            evidence_mode='automatic_paired_linear_geometry_draft',semantic_part_role_confirmed=False,
            OCR_transcription_confirmed=False,physical_geometry_approved=False)
        relation['id']='paired-linear/'+object_sha(relation)[:24]
        pending.append(relation);row.update(status='geometric_relation_ready',reason=None,relation_id=relation['id'])
    claims=Counter(('head',h) for r in pending for h in r['head_ids'])
    claims.update(('text',t) for r in pending for t in r['ocr_line_ids'])
    kept=[]
    for r in pending:
        if any(claims['head',h]>1 for h in r['head_ids']) or any(claims['text',t]>1 for t in r['ocr_line_ids']):
            next(d for d in decisions if d.get('relation_id')==r['id']).update(status='rejected',reason='competing_head_or_text_binding')
        elif limited:next(d for d in decisions if d.get('relation_id')==r['id']).update(status='rejected',reason='producer_incomplete')
        else:kept.append(r)
    return dict(schema_version='paired-linear-relations/1.0',policy=POLICY,complete=not limited,
        source_sha256=sha(gray),processed_size_px=list(gray.shape[::-1]),relations=kept,decisions=decisions,
        assigned_head_pairs=len(heads)*(len(heads)-1)//2,shape_valid_head_pairs=len(decisions),head_rejections=head_rejections,
        source_support_points=count,physical_units_confirmed=False,source_pixels_modified=False,Web_updated=False)
