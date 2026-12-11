"""Certify observed finite-width rulings; never relabel or consume their ink."""
from collections import Counter
import math
from unittest.mock import patch
from threading import current_thread,main_thread
import cv2
import numpy as np
from cad_recovery import text_digital_edges_v1 as frame
from cad_recovery import native_text_publication_v1 as old
from cad_recovery.native_annotation_plan_v1 import polygon_mask

VERSION='digital-stroke-margin-ruling/1'
_active=False


class BudgetExceeded(ValueError):
    pass


class Budget:
    def __init__(self,maximum_samples=None,*,cancelled=None):
        limit=frame.POLICY['maximum_source_samples']
        maximum_samples=limit if maximum_samples is None else maximum_samples
        if type(maximum_samples) is not int or not 0<=maximum_samples<=limit:
            raise ValueError('Additional source budget exceeds fixed native-frame limit')
        self.limit=maximum_samples;self._limit=maximum_samples;self.samples=0;self._paid=0
        self.cancelled=cancelled or (lambda:False)
        self.policy=dict(frame.POLICY);self.margin_policy=dict(old.POLICY)
        self.calls=0;self.digital_accepts=0;self.legacy_accepts=0

    def guard(self):
        if self.cancelled():raise InterruptedError('cancelled')
        if self.policy!=frame.POLICY or self.margin_policy!=old.POLICY:raise ValueError('Ruling policy changed')
        if self.samples!=self._paid:raise ValueError('Additional source counter changed')
        if self.limit!=self._limit:raise ValueError('Additional source limit changed')

    def charge(self,count):
        self.guard()
        if type(count) is not int or count<0:raise ValueError('Invalid source query count')
        if self.samples+count>self.limit:raise BudgetExceeded('additional_source_query_budget')
        self.samples+=count;self._paid=self.samples

    def stats(self):
        self.guard()
        return dict(limit=self.limit,samples=self.samples,calls=self.calls,
                    digital_accepts=self.digital_accepts,legacy_accepts=self.legacy_accepts)


def digital_margin(labels,identity,polygon,budget):
    budget.guard();budget.calls+=1
    if labels.ndim!=2 or not np.issubdtype(labels.dtype,np.integer) or labels.size>4_000_000:
        raise ValueError('Bounded source connected-component labels required')
    if type(identity) not in (int,np.int32,np.int64) or identity<=0:raise ValueError('Positive component identity required')
    p=np.asarray(polygon,float)
    if p.shape!=(4,2) or not np.isfinite(p).all():raise ValueError('Finite OCR quadrilateral required')
    u=p[1]-p[0];v=p[3]-p[0];width=np.linalg.norm(u);height=np.linalg.norm(v)
    if min(width,height)<1 or np.linalg.norm(p[2]-(p[1]+p[3]-p[0]))>2:return None
    A=np.c_[u,v]
    if abs(np.linalg.det(A))<1:return None
    inverse=np.linalg.inv(A);h,w=labels.shape
    pad=int(np.ceil(height*.3+2));lo=np.maximum(0,np.floor(p.min(0)-pad).astype(int))
    hi=np.minimum([w,h],np.ceil(p.max(0)+pad+1).astype(int))
    if np.any(hi<=lo):return None
    budget.charge(int(np.prod(hi-lo)))
    component=labels[lo[1]:hi[1],lo[0]:hi[0]]==identity
    ys,xs=np.nonzero(component);points=np.c_[xs+lo[0],ys+lo[1]]
    local=(points-p[0])@inverse.T
    inside=(local[:,0]>=0)&(local[:,0]<=1)&(local[:,1]>=0)&(local[:,1]<=1)
    selected=points[inside];q=local[inside]
    if len(q)<3:return None
    margin=old.POLICY['margin_fraction']
    if not (np.all(q[:,1]<=margin) or np.all(q[:,1]>=1-margin)):return None
    if np.ptp(q[:,0])<old.POLICY['minimum_line_fraction']:return None
    center=selected.mean(0);_,_,vectors=np.linalg.svd(selected-center,full_matrices=False)
    area_direction=vectors[0]
    if abs(float(area_direction@u))/width<np.cos(np.deg2rad(old.POLICY['maximum_parallel_angle_deg'])):return None
    old_band=(local[:,1]>=q[:,1].min()-.05)&(local[:,1]<=q[:,1].max()+.05)
    if not np.any(old_band&((local[:,0]<-.05)|(local[:,0]>1.05))):return None
    mask=polygon_mask(component.shape,p-lo)
    major=int(np.argmax(np.abs(u)));minor=1-major
    comp=component.T if major==0 else component
    region=mask.T if major==0 else mask
    observed=comp&region
    rows=np.flatnonzero(observed.any(1))
    if len(rows)<frame.POLICY['minimum_sections'] or len(rows)>frame.POLICY['maximum_columns']:return None
    if not np.all(np.diff(rows)==1):return None
    lows=[];highs=[];uncensored=[]
    for row in rows:
        budget.guard();indices=np.flatnonzero(observed[row])
        if not len(indices) or len(indices)>frame.POLICY['maximum_cross_section_pixels']:return None
        if not np.all(np.diff(indices)==1):return None
        low,high=int(indices[0]),int(indices[-1]);lows.append(low);highs.append(high)
        budget.charge(2)
        uncensored.append(low>0 and high+1<comp.shape[1] and not comp[row,low-1] and not comp[row,high+1])
    lows=np.asarray(lows);highs=np.asarray(highs);valid=np.asarray(uncensored,bool)
    if int(valid.sum())<frame.POLICY['minimum_sections']:return None
    all_x=np.arange(comp.shape[0])+lo[major]
    x=rows[valid]+lo[major];lower=lows[valid]+lo[minor];upper=highs[valid]+lo[minor]
    budget.charge(int(4*len(x)))
    top=frame.digital_edge(x,lower,all_x);bottom=frame.digital_edge(x,upper,all_x)
    if top is None or bottom is None:return None
    pair=frame.couple_edges(top,bottom,x,lower,upper,all_x)
    if pair is None or not all(edge['source_fit_exact'] for edge in pair):return None
    top,bottom=pair
    lower_all=top['mid']-lo[minor];upper_all=bottom['mid']-lo[minor]
    if np.any(lower_all[rows]<0) or np.any(upper_all[rows]>=comp.shape[1]) or np.any(lower_all>upper_all):return None
    across=np.arange(comp.shape[1])[None,:]
    predicted=(across>=lower_all[:,None])&(across<=upper_all[:,None])
    budget.charge(int(comp.size))
    if not np.array_equal(predicted&region,observed):return None
    centers=np.zeros((len(rows),2));centers[:,major]=rows+lo[major]
    centers[:,minor]=(top['mid'][rows]+bottom['mid'][rows])/2
    centered=centers-centers.mean(0);_,_,vectors=np.linalg.svd(centered,full_matrices=False);direction=vectors[0]
    errors=np.linalg.norm(centered-(centered@direction)[:,None]*direction,axis=1)
    if errors.max()>old.POLICY['maximum_line_error_px'] or np.percentile(errors,95)>old.POLICY['p95_line_error_px']:return None
    if abs(float(direction@u))/width<np.cos(np.deg2rad(old.POLICY['maximum_parallel_angle_deg'])):return None
    # Require observed, uninterrupted continuation into an actual source column
    # beyond the OLD +/-5% longitudinal boundary; no extrapolated white bridge.
    continuation=None
    for start,step,stop in ((int(rows[0]),-1,-1),(int(rows[-1]),1,comp.shape[0])):
        for column in range(start,stop,step):
            low,high=int(lower_all[column]),int(upper_all[column])
            if low<=0 or high+1>=comp.shape[1] or high-low+1>frame.POLICY['maximum_cross_section_pixels']:break
            budget.charge(high-low+3)
            if not np.all(comp[column,low:high+1]) or comp[column,low-1] or comp[column,high+1]:break
            point=np.zeros(2);point[major]=column+lo[major];point[minor]=(low+high)/2+lo[minor]
            uv=(point-p[0])@inverse.T
            if not q[:,1].min()-.05<=uv[1]<=q[:,1].max()+.05:break
            if uv[0]<-.05 or uv[0]>1.05:
                continuation=dict(source_column=int(point[major]),source_center=point.tolist(),u=float(uv[0]));break
        if continuation is not None:break
    if continuation is None:return None
    budget.digital_accepts+=1
    return dict(component_id=int(identity),version=VERSION,method='source_exact_shared_slope_digital_boundaries',
        intersecting_pixels=len(q),u_span=[float(q[:,0].min()),float(q[:,0].max())],
        v_span=[float(q[:,1].min()),float(q[:,1].max())],major_axis=major,
        uncensored_sections=int(valid.sum()),observed_columns=len(rows),
        observed_width_across_px=[int((upper-lower+1).min()),int((upper-lower+1).max())],
        shared_slope=True,source_cells_exact=True,centerline_residuals=True,
        max_line_error_px=float(errors.max()),p95_line_error_px=float(np.percentile(errors,95)),
        continuation=continuation,ruling_pixels_preserved=True)


def margin_line(labels,identity,polygon,budget):
    budget.guard()
    result=old.margin_line(labels,identity,polygon)
    if result is not None:
        budget.legacy_accepts+=1;return result
    return digital_margin(labels,identity,polygon,budget)


def compile_annotations(packet,annotations,*,cancelled=None):
    """Existing publication policy; only the ruling proof can gain evidence."""
    global _active
    if _active or current_thread() is not main_thread():raise RuntimeError('Dedicated serial publication scope required')
    budget=Budget(cancelled=cancelled);original=old.margin_line
    def consider(labels,identity,polygon):
        budget.guard();result=original(labels,identity,polygon)
        if result is not None:
            budget.legacy_accepts+=1;return result
        return digital_margin(labels,identity,polygon,budget)
    _active=True
    try:
        with patch.object(old,'margin_line',consider):
            result=old.compile_annotations(packet,annotations)
    finally:_active=False
    result['publication_proof'].update(version=VERSION,source_budget=budget.stats(),
        old_margin_policy_unchanged=True,only_full_glyph_components_consumed=True,
        ruling_and_partial_pixels_consumed=False,GT_used=False)
    return result
