"""Per-source-path fitting over a complete graph; isolated candidate only.

Global shared nodes/ownership are built before fitting. The existing per-path
model/recursion/quality limits remain; a page is no longer cut at8192 fit calls.
Long paths are validated against a whole model in bounded validation chunks.
"""
from collections import Counter
from contextlib import contextmanager
import math
from unittest.mock import patch

import cv2
import numpy as np

from . import joint_shape_v1 as joint
from . import anchored_curve_fit_v1 as anchored
from .curve_graph_metrics_v1 import distance, native
from .stroke_curve_control_v1 import distance_to_polyline


def evidence_error(points,candidate):
    modeled=joint.sample(candidate,.5)
    forward=np.concatenate([distance(points[i:i+4096],candidate) for i in range(0,len(points),4096)])
    # Each source-segment chunk overlaps its neighbor by one vertex; take the
    # distance minimum across all chunks, never validate only local fragments.
    reverse=[]
    for i in range(0,len(modeled),4096):
        q=modeled[i:i+4096];d=np.full(len(q),np.inf)
        for j in range(0,len(points)-1,4095):
            d=np.minimum(d,distance_to_polyline(q,points[j:j+4096]))
        reverse.append(d)
    errors=np.r_[forward,np.concatenate(reverse)]
    return dict(p95=float(np.percentile(errors,95)),maximum=float(errors.max()),
                rmse=float(np.sqrt(np.mean(errors**2))))


def long_fit(points,closed,ink,matrix,account,*,protected_anchor=False):
    if len(points)<=4096:
        return ORIGINAL_FIT(points,closed,ink,matrix,account,protected_anchor=protected_anchor)
    if account['calls']>=8192:
        account['incomplete']=True;return None,'fit_budget'
    account['calls']+=1
    length=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
    if length<12:return None,'short_observation'
    a,b=points[[0,-1]];line=None;line_rmse=None
    if not closed and np.linalg.norm(b-a)>=12:
        line=dict(kind='line',points_px=[a.tolist(),b.tolist()])
        error=evidence_error(points,line);line_rmse=error['rmse']
        if error['p95']>1.25 or error['maximum']>2 or not joint.native_support(joint.to_input(line,matrix),ink):
            line=None
        else:line['fit_error_native_px']=error
    solution=joint.circle_solution(points,closed,max(ink.shape)*float(matrix[0][0])*4,
        a if closed and protected_anchor else None)
    uncertain=False
    if solution is not None:
        center,radius,sensitivity=solution
        angles=np.unwrap(np.arctan2(points[:,1]-center[1],points[:,0]-center[0]))
        delta=float(angles[-1]-angles[0]);sweep=2*math.pi if closed else abs(delta)
        start=float(angles[0] if delta>0 else angles[-1])
        curve=dict(kind='circle' if closed else 'arc',center_px=center.tolist(),radius_px=radius)
        if not closed:curve.update(start_angle_deg=math.degrees(start)%360,sweep_angle_deg=math.degrees(sweep))
        radial=np.abs(np.linalg.norm(points-center,axis=1)-radius)
        rmse=float(np.sqrt(np.mean(radial**2)))
        eligible=closed or (math.radians(20)<=sweep<2*math.pi-1e-7
            and radius*(1-math.cos(min(sweep,math.pi)/2))>=1
            and (line is None or rmse<=line_rmse*.65))
        if eligible and np.percentile(radial,95)<=1.25 and radial.max()<=2:
            error=evidence_error(points,curve)
            supported=error['p95']<=1.25 and error['maximum']<=2 and joint.native_support(joint.to_input(curve,matrix),ink)
            if supported and sensitivity<=2:
                curve.update(fit_error_native_px=error,parameter_sensitivity_native_px=sensitivity,
                    uncertainty_calibrated=False,radial_resolution_native_px=.5,
                    closed_anchor_fixed=bool(closed and protected_anchor))
                return curve,None
            uncertain=supported and sensitivity>2
    if line is not None:return line,None
    return None,'uncertain_curve_no_fragmentation' if uncertain else 'no_supported_model'


ORIGINAL_FIT=joint.fit_native


def validate(ink,skeleton,matrix):
    if (ink.dtype!=np.uint8 or skeleton.dtype!=np.uint8 or ink.shape!=skeleton.shape
            or ink.ndim!=2 or not 0<ink.size<=4194304):raise ValueError('Bounded aligned ink/skeleton required')
    if np.any((skeleton>0)&(ink==0)):raise ValueError('Skeleton outside observed ink')
    native(dict(kind='line',points_px=[[0,0],[1,1]]),matrix)


def extract_joint(ink,skeleton,*,input_to_native,move_nodes,cancelled=None):
    validate(ink,skeleton,input_to_native)
    source,stats=joint.source_paths(skeleton,np.eye(3))
    paths,nodes=joint.joint_nodes(source,input_to_native,ink,enabled=move_nodes)
    incidence=Counter(tuple(p) for c in source if len(c['points_px'])>1
        for p in (c['points_px'][0],c['points_px'][-1]))
    output=[];intervals=[];calls=0;incomplete=False;largest=0
    with patch.object(joint,'fit_native',long_fit):
        for c in source:
            check_cancel(cancelled)
            account=dict(calls=0,incomplete=False);points=paths[c['path_id']]
            parts,reason=joint.partition(points,c['closed'],ink,input_to_native,account,
                protected_anchor=c['closed'] and incidence[tuple(c['points_px'][0])]>2)
            calls+=account['calls'];largest=max(largest,account['calls']);incomplete|=account['incomplete']
            if not parts:parts=[(0,len(points)-1,dict(kind='polyline',points_px=points.tolist(),closed=c['closed'],reason=reason))]
            for low,high,shape in parts:
                section=f"{c['path_id']}:{low}-{high}"
                shape=joint.to_input(shape,input_to_native)
                shape.update(id=f"{'joint' if move_nodes else 'native-fixed'}-{len(output):05d}",
                    path_id=c['path_id'],source_observation_id=c['id'],interval_id=section,
                    source_index_interval=[low,high],support_points=c['points_px'][low:high+1],
                    classification='unclassified',semantic_role='unknown',semantic_ownership_confirmed=False,
                    physical_geometry_approved=False,review_status='unresolved' if shape['kind']=='polyline' else 'proposal_requires_review')
                output.append(shape)
                intervals.append(dict(id=section,source_path_id=c['path_id'],primitive_id=shape['id'],
                    source_index_interval=[low,high],ownership='unknown'))
    dt=cv2.distanceTransform(ink,cv2.DIST_L2,5)
    for c in output:c['local_width']=joint.width_evidence(c,ink,dt)
    counts=Counter(c['path_id'] for c in output)
    return dict(candidates=output,source=source,nodes=nodes,intervals=intervals,
        analysis={**stats,'fit_calls':calls,'maximum_fit_calls_per_source':largest,
            'search_incomplete':bool(stats['search_incomplete'] or incomplete),
            'maximum_parts_per_source_path':max(counts.values(),default=0),
            'source_pixels_erased':0,'semantic_ownership_confirmed':False,
            'fitting_budget_scope':'whole_source_path_not_whole_page'})


def extract_anchored(ink,skeleton,*,conditioned,input_to_native,cancelled=None):
    validate(ink,skeleton,input_to_native)
    source,stats=anchored.source_paths(skeleton,np.eye(3));output=[];calls=0;largest=0;incomplete=False
    incidence=Counter(tuple(p) for c in source if len(c['points_px'])>1
        for p in (c['points_px'][0],c['points_px'][-1]))
    for c in source:
        check_cancel(cancelled)
        account=dict(calls=0);p=np.asarray(c['points_px'],float)
        parts=anchored.split(p,c['closed'],ink,account,conditioned,float(input_to_native[0][0]),
            protected_anchor=c['closed'] and incidence[tuple(p[0])]>2)
        parts=anchored.merge(parts,ink,account,conditioned,float(input_to_native[0][0]))
        calls+=account['calls'];largest=max(largest,account['calls'])
        incomplete|=account['calls']>=8192 or any(x.get('reason')=='fit_budget' for x in parts)
        for part in parts:
            part.update(path_id=c['path_id'],classification='unclassified',semantic_role='unknown',
                semantic_ownership_confirmed=False,physical_geometry_approved=False,
                review_status='unresolved' if part['kind']=='polyline' else 'proposal_requires_review')
        output.extend(parts)
    dt=cv2.distanceTransform(ink,cv2.DIST_L2,5)
    for i,c in enumerate(output):
        c['id']=f"{'conditioned' if conditioned else 'anchored'}-{i:05d}"
        c['local_width']=anchored.width_evidence(c,ink,dt)
    return dict(candidates=output,source=source,analysis={**stats,'fit_calls':calls,
        'maximum_fit_calls_per_source':largest,'search_incomplete':bool(stats['search_incomplete'] or incomplete),
        'isolated_observations_retained':stats['isolated_pixels'],
        'fitting_budget_scope':'whole_source_path_not_whole_page'})


def check_cancel(cancelled):
    if cancelled is not None and cancelled():
        from .resumable_source_paths_v1 import Cancelled
        raise Cancelled('Curve extraction cancelled before next complete source path')


@contextmanager
def continued_extractors(*,cancelled=None):
    def first(*args,**kw):return extract_joint(*args,cancelled=cancelled,**kw)
    def second(*args,**kw):return extract_anchored(*args,cancelled=cancelled,**kw)
    with patch.object(joint,'extract',first),patch.object(anchored,'extract',second):yield
