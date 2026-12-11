"""Publish whole owned glyphs when only a separate margin ruling crosses ROI."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from .native_annotation_plan_v1 import compile_annotations as baseline,polygon_mask
from .dataset_layout_v1 import encoded,digest
from .native_cad_layers_candidate_v2 import export_candidate as _previous_export

POLICY=dict(margin_fraction=.20,minimum_line_fraction=.60,maximum_line_error_px=2.,
    p95_line_error_px=1.25,maximum_parallel_angle_deg=10.,maximum_texts=10000)


def margin_line(labels,identity,polygon):
    p=np.asarray(polygon,float);u=p[1]-p[0];v=p[3]-p[0];width=np.linalg.norm(u);height=np.linalg.norm(v)
    if min(width,height)<1 or np.linalg.norm(p[2]-(p[1]+p[3]-p[0]))>2:return None
    A=np.c_[u,v]
    if abs(np.linalg.det(A))<1:return None
    inverse=np.linalg.inv(A);h,w=labels.shape
    pad=int(np.ceil(height*.3+2));lo=np.maximum(0,np.floor(p.min(0)-pad).astype(int));hi=np.minimum([w,h],np.ceil(p.max(0)+pad+1).astype(int))
    ys,xs=np.nonzero(labels[lo[1]:hi[1],lo[0]:hi[0]]==identity)
    points=np.c_[xs+lo[0],ys+lo[1]];local=(points-p[0])@inverse.T
    inside=(local[:,0]>=0)&(local[:,0]<=1)&(local[:,1]>=0)&(local[:,1]<=1)
    selected=points[inside];q=local[inside]
    if len(q)<3:return None
    margin=POLICY['margin_fraction']
    if not (np.all(q[:,1]<=margin) or np.all(q[:,1]>=1-margin)):return None
    if np.ptp(q[:,0])<POLICY['minimum_line_fraction']:return None
    center=selected.mean(0);_,_,vectors=np.linalg.svd(selected-center,full_matrices=False);direction=vectors[0]
    errors=np.linalg.norm(selected-center-((selected-center)@direction)[:,None]*direction,axis=1)
    if errors.max()>2 or np.percentile(errors,95)>1.25:return None
    if abs(float(direction@u))/width<np.cos(np.deg2rad(10)):return None
    band=(local[:,1]>=q[:,1].min()-.05)&(local[:,1]<=q[:,1].max()+.05)
    if not np.any(band&((local[:,0]<-.05)|(local[:,0]>1.05))):return None
    return dict(component_id=int(identity),intersecting_pixels=len(q),
        u_span=[float(q[:,0].min()),float(q[:,0].max())],v_span=[float(q[:,1].min()),float(q[:,1].max())],
        max_line_error_px=float(errors.max()),p95_line_error_px=float(np.percentile(errors,95)),
        ruling_pixels_preserved=True)


def compile_annotations(packet,annotations):
    plan=baseline(packet,annotations);gray=packet['gray']
    if len(plan['text'])>POLICY['maximum_texts']:raise ValueError('Publication text budget')
    raw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    _,labels,_,_=cv2.connectedComponentsWithStats(raw,connectivity=8)
    claims=Counter(i for row in plan['text'] for i in row['full_components'])
    proof=[]
    for row in plan['text']:
        if row['visible']:continue
        reason='ambiguous_or_conflicting_ownership'
        safe=(not row['conflict'] and not row['orientation_uncertain'] and bool(row['full_components'])
            and not row['consumed_by_dimension'] and bool(row['partial_components'])
            and all(claims[i]==1 for i in row['full_components']))
        lines=[]
        if safe:
            for identity in row['partial_components']:
                evidence=margin_line(labels,identity,row['line']['polygon_px'])
                if evidence is None:reason='partial_component_not_a_separate_margin_line';break
                lines.append(evidence)
            else:
                owned=np.isin(labels,row['full_components'])
                # Full components are the only newly consumed pixels. Partial ruling is untouched.
                if np.any(owned&plan['replacement']):raise ValueError('New text ownership overlaps existing annotation')
                plan['replacement']|=owned;plan['text_replacement']|=owned
                row['visible']=True;row['reason']=None;reason='whole_glyphs_separate_margin_ruling'
        proof.append(dict(ocr_line_id=row['line']['id'],promoted=reason=='whole_glyphs_separate_margin_ruling',
            reason=reason,rulings=lines,full_components=row['full_components'],partial_components=row['partial_components']))
    plan['publication_proof']=dict(version='margin-ruling/1.0',policy=POLICY,decisions=proof)
    return plan


def export_candidate(packet,annotations,target,*,protected=None,render=True):
    from . import native_annotation_export_v2 as exporter
    captures=[]
    def compile(packet,annotations):
        plan=compile_annotations(packet,annotations);captures.append(plan['publication_proof']);return plan
    with patch.object(exporter,'compile_annotations',compile):
        report=_previous_export(packet,annotations,target,protected=protected,render=render)
    if len(captures)!=1:raise ValueError('Exactly one publication plan required')
    proof=captures[0];proof['dxf_sha256']=digest(Path(target))
    report['text_publication']=proof
    Path(target).with_name('text-publication-proof.json').write_bytes(encoded(proof))
    Path(target).with_suffix('.json').write_bytes(encoded(report))
    return report
