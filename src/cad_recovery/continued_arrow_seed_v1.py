"""Whole-domain legacy arrow paths with bounded temporary strip allocations.

Every strip still uses the original numerical functions, including the live
native-head hooks. Portions share one raw ledger and one final deduplication.
No independent page tiles or per-portion head IDs are introduced.
"""
from collections import Counter
import math
import cv2
import numpy as np
from . import arrow_path_recovery_v1 as old
from .family_catalog_v2 import require
from .continued_interval_support_v1 import checkpoint,record

POLICY={**old.POLICY,'version':'continued-arrow-seed/1.0','maximum_paths':65535,
    'maximum_arc_paths':65535,'maximum_raw_heads':8192,
    'sample_pixels_scope':'portion; each strip released before the next',
    'numerical_rules_changed':False,'global_deduplication':True}


def search(gray,*,lines=(),arcs=(),stroke_px=3,include_arcs=True,text_polygons=()):
    require(isinstance(gray,np.ndarray) and gray.ndim==2 and gray.dtype==np.uint8
        and 0<gray.size<=POLICY['maximum_pixels'],'Expected bounded uint8 gray raster')
    require(np.isfinite(stroke_px) and 1<=stroke_px<=24,'Invalid source stroke width')
    for polygon in text_polygons:
        p=np.asarray(polygon)
        require(p.ndim==2 and p.shape[1]==2 and len(p)>=3 and np.isfinite(p).all(),'Invalid saved text polygon')
    for c in lines:
        if c.get('kind')=='line':
            p=np.asarray(c['points_px'])
            require(p.shape==(2,2) and np.isfinite(p).all() and np.linalg.norm(p[1]-p[0])>0 and c.get('id'),'Invalid supporting line')
    for c in arcs:
        require(c.get('kind')=='arc' and np.asarray(c['center_px']).shape==(2,)
            and np.isfinite([*c['center_px'],c['radius_px'],c['start_angle_deg'],c['sweep_angle_deg']]).all()
            and c['radius_px']>0 and 0<c['sweep_angle_deg']<360 and c.get('id'),'Invalid open-arc proposal')
    paths=[old.path_for(c) for c in lines if c.get('kind')=='line']
    paths.sort(key=lambda p:-p['length'])
    if include_arcs:paths=[old.path_for(c) for c in arcs]+paths
    require(len(paths)<=POLICY['maximum_paths'],'Arrow source path domain exceeds 65535')
    require(len({p['id'] for p in paths})==len(paths),'Unique arrow source path IDs required')
    _,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    distance=cv2.distanceTransform(255-mask,cv2.DIST_L2,3)
    reasons=Counter();decisions=[];limits=[];candidates=[];sampled=portion_pixels=portions=0
    max_strip=0
    for path in paths:
        checkpoint('legacy_arrow_seed_path')
        if path['length']>POLICY['maximum_path_length_px']:
            limits.append('path_length_budget');continue
        justified,events=old.arc_head_evidence(mask,path,stroke_px,distance)
        if not justified:
            reasons['arc_without_revalidated_head_boundary']+=1
            decisions.append(dict(path_id=path['id'],kind=path['kind'],status='excluded',events=events));continue
        scale=min(1.,POLICY['target_stroke_px']/stroke_px)
        halo=min(POLICY['maximum_head_halo_px'],POLICY['head_halo_in_strokes']*stroke_px)
        cost=(2*old.PROFILE_RADIUS+1)*(math.ceil((path['length']+2*halo)*scale)+2*old.MARGIN+1)
        if cost>POLICY['maximum_sample_pixels']:
            limits.append('strip_pixel_budget');break
        if portions==0 or portion_pixels+cost>POLICY['maximum_sample_pixels']:
            portions+=1;portion_pixels=0
        strip,transform=old.normalized_strip(gray,path,stroke_px)
        sampled+=transform['sample_pixels'];portion_pixels+=transform['sample_pixels']
        max_strip=max(max_strip,transform['sample_pixels'])
        support_line=dict(id=path['id'],points_px=[[old.MARGIN,old.PROFILE_RADIUS],
            [old.MARGIN+transform['length'],old.PROFILE_RADIUS]])
        raw=old._line_arrows(strip,support_line)
        for proposal in raw:
            checkpoint('legacy_arrow_seed_proposal')
            localized,method=old.localize_tip(proposal,strip)
            candidate=old.native_candidate(localized,path,transform)
            if candidate is None:reasons['degenerate_native_head']+=1;continue
            candidate['evidence']['tip_localization']=method
            if method!='unique_taper_local_raster_junction':
                candidate=old.native_junction(candidate,mask,stroke_px,lines,text_polygons)
            allowed,check=old.native_head_check(candidate,mask,stroke_px,text_polygons)
            if not allowed:reasons[check['reason']]+=1;continue
            candidate['evidence'].update(native_head_check=check,
                arc_head_boundary_events=events if path['kind']=='arc' else [])
            candidates.append(candidate)
            if len(candidates)>=POLICY['maximum_raw_heads']:
                limits.append('raw_head_budget');break
        decisions.append(dict(path_id=path['id'],kind=path['kind'],status='examined',
            normalized_scale=transform['scale'],strip_pixels=transform['sample_pixels'],legacy_strip_candidates=len(raw)))
        # Release all strip-dependent arrays; portions do not accumulate images.
        del strip,transform,raw
        if limits and limits[-1]=='raw_head_budget':break
    checkpoint('legacy_arrow_seed_global_merge')
    merged=old.combine(candidates)
    if len(merged)>POLICY['maximum_candidates']:limits.append('candidate_budget')
    analysis=dict(paths_assigned=len(paths),paths_examined=sum(r['status']=='examined' for r in decisions),
        sample_pixels=sampled,rejections=dict(reasons),limits=sorted(set(limits)),path_decisions=decisions,
        continuation=dict(portions=portions,maximum_strip_pixels=max_strip,
            sample_pixels_per_portion=POLICY['maximum_sample_pixels'],raw_heads=len(candidates),
            global_unique_heads=len(merged),all_paths_accounted=len(decisions)==len(paths)))
    record('legacy_arrow_seed',**{k:analysis[k] for k in ('paths_assigned','paths_examined','sample_pixels','continuation')})
    return dict(schema_version='arrow-path-recovery/continued/1.0',policy=POLICY,candidates=merged[:POLICY['maximum_candidates']],
        analysis=analysis,search_incomplete=bool(limits),production_admitted=False,
        physical_geometry_approved=False,CAD_promotions=0)
