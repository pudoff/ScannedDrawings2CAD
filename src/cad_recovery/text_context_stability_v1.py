"""Withhold new publication if one wider original context disagrees literally."""
from copy import deepcopy
import cv2
import numpy as np
from .native_resolution_probe_v1 import transform
from .text_publication_native_v1 import NativeRereader
from .residual_text_publication_v1 import literal
from .grid_role_revision_v1 import sha
from .pipeline import write_json

POLICY=dict(version='source-text-context-stability/1.0',extra_baseline_heights=1.,extra_normal_heights=.5,
    queries_per_previously_confirmed_line=1,maximum_crop_pixels=4000000,maximum_side=2000,
    resize_applied=False,morphology_applied=False,context_ink_consumed=False,
    confidence_selects_reading=False,raw_changed=False)


def context_box(polygon,matrix):
    p=np.asarray(polygon,float)
    if p.shape!=(4,2) or not np.isfinite(p).all():raise ValueError('Finite source OCR quadrilateral required')
    u=(p[1]-p[0]+p[2]-p[3])/2;v=(p[3]-p[0]+p[2]-p[1])/2
    width,height=np.linalg.norm(u),np.linalg.norm(v)
    if min(width,height)<=0 or abs(np.linalg.det(np.stack([u,v])))<1e-8:
        raise ValueError('Nondegenerate source text orientation required')
    along=u/width*height*POLICY['extra_baseline_heights']
    normal=v*POLICY['extra_normal_heights']
    expanded=p+np.array([-along-normal,along-normal,along+normal,-along+normal])
    q=transform(expanded,matrix)
    return [*np.floor(q.min(0)).astype(int).tolist(),*(np.ceil(q.max(0)).astype(int)+1).tolist()]


class ContextRereader(NativeRereader):
    def __init__(self,*args,previous,**kwargs):
        super().__init__(*args,**kwargs)
        self.previous={r['ocr_line_id']:r for r in previous['decisions']}
        if len(self.previous)!=len(previous['decisions']):raise ValueError('Duplicate previous OCR decisions')
        if previous['source_pixel_sha256']!=self.working_sha:raise ValueError('Previous source frame differs')

    def __call__(self,line,unused_box,working_sha):
        if working_sha!=self.working_sha:raise ValueError('Context frame differs')
        old=self.previous[line['id']]
        if old['raw']!=line['raw']:raise ValueError('Previous OCR literal differs')
        prior=old.get('native_evidence',{})
        if not old['promoted']:
            return dict(confirmed=False,reason='previous_publication_not_confirmed')
        if (not prior.get('confirmed') or prior.get('source_sha256')!=self.source_sha
                or prior.get('working_source_sha256')!=working_sha or prior.get('ocr_line_id')!=line['id']
                or literal(prior['raw'])!=literal(line['raw'])):raise ValueError('Prior native proof differs')
        evidence=deepcopy(prior);evidence['confirmed']=False
        box=context_box(line['polygon_px'],self.matrix);l,t,r,b=box;w,h=r-l,b-t
        evidence['context_stability']=detail=dict(policy=POLICY,source_box=box,confirmed=False)
        if (l<0 or t<0 or r>self.page.width or b>self.page.height or min(w,h)<=0
                or w*h>POLICY['maximum_crop_pixels'] or max(w,h)>POLICY['maximum_side']):
            detail['reason']='context_boundary_or_budget'
        else:
            gray=self.page.crop(box);detail['native_gray_sha256']=sha(gray)
            readings=self.engine.recognize(np.repeat(gray[:,:,None],3,axis=2))
            if sha(gray)!=detail['native_gray_sha256']:raise ValueError('OCR changed original context')
            detail['readings']=readings
            if len(readings)!=1:detail['reason']='context_reading_not_single'
            elif literal(readings[0]['raw'])!=literal(line['raw']):detail['reason']='context_literal_disagreement'
            else:detail.update(reason='literal_stable_in_original_context',confirmed=True)
        evidence['confirmed']=detail['confirmed'];evidence['reason']=detail['reason']
        self.queries.append(evidence)
        return evidence

    def close(self):
        self.page.close()
        write_json(self.folder/'native-queries.json',dict(policy=POLICY,source_sha256=self.source_sha,
            working_source_sha256=self.working_sha,engine=self.engine.provenance,queries=self.queries,
            reference_text_used_in_inference=False))
