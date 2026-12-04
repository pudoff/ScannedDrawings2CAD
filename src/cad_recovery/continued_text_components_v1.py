"""Whole eligible glyph domain; alignment remains evidence, not OCR text."""
import numpy as np
import cv2
from .stroke_roles_v1 import checked_gray,foreground
from .continued_interval_support_v1 import checkpoint
POLICY={'maximum_components':4096}

def text_components(gray,stroke):
    checked_gray(gray)
    if not np.isfinite(stroke) or not 1<=stroke<=24:raise ValueError('Invalid search stroke')
    ink=foreground(gray); n,labels,stats,centers=cv2.connectedComponentsWithStats(ink,connectivity=8)
    eligible=[]
    for i in range(1,min(n,POLICY['maximum_components']+1)):
        x,y,w,h,area=map(int,stats[i]);extent=max(w,h);minor=min(w,h)
        if not max(5,1.5*stroke)<=extent<=min(120,24*stroke) or minor<2:continue
        aspect=w/max(h,1)
        if not .12<=aspect<=2 or not .06<=area/(w*h)<=.92:continue
        eligible.append({'id':i,'box':[x,y,x+w,y+h],'width':w,'height':h,'center':centers[i].tolist()})
    truncated=False
    eligible=sorted(eligible,key=lambda c:(-(c['width']*c['height']),c['id']))
    groups=[];selected=set()
    for vertical in (False,True):
        items=sorted(eligible,key=lambda c:(c['center'][0] if vertical else c['center'][1],c['id']))
        for seed in items:
            checkpoint('text_context_alignment')
            h=seed['width'] if vertical else seed['height'];across=seed['center'][0 if vertical else 1]
            aligned=[c for c in items if abs(c['center'][0 if vertical else 1]-across)<=.6*h
                and 1/1.6<=(c['width'] if vertical else c['height'])/h<=1.6]
            aligned.sort(key=lambda c:c['box'][1 if vertical else 0])
            runs=[];run=[];last=None
            for c in aligned:
                lo=c['box'][1 if vertical else 0];hi=c['box'][3 if vertical else 2]
                if last is not None and lo-last>2*h:
                    if len(run)>=3:runs.append(run)
                    run=[]
                run.append(c);last=hi
            if len(run)>=3:runs.append(run)
            for run in runs:
                ids=tuple(sorted(c['id'] for c in run))
                if any(tuple(g['component_ids'])==ids for g in groups):continue
                boxes=np.array([c['box'] for c in run]);box=[int(boxes[:,0].min()),int(boxes[:,1].min()),int(boxes[:,2].max()),int(boxes[:,3].max())]
                groups.append({'component_ids':list(ids),'box':box,'vertical':vertical,'authority':'automatic_shape_alignment_only'})
                selected.update(ids)
    component=np.isin(labels,list(selected)).astype(np.uint8)*255
    bbox=np.zeros_like(gray)
    for group in groups:
        x,y,r,b=group['box'];bbox[y:b,x:r]=255
    return {'component_mask':component,'bbox_mask':bbox,'groups':groups,
        'component_count':len(eligible),'observed_components':n-1,'search_incomplete':truncated or n-1>POLICY['maximum_components']}
