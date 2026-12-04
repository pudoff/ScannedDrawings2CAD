"""Withdraw unreviewed PART claims contradicted by their own table-rule context.

This is an abstention, never a new TABLE/FRAME assignment. No rectangle is
painted and no geometry/pixel is deleted. Shared source seeds remain undecided.
"""
import math
from copy import deepcopy
import cv2
import numpy as np
from .continued_grid_role_revision_v1 import check_authority,sha
from .continued_source_region_roles_v1 import straight_source
from .supported_role_overlay_v1 import source_ownership
from .continued_part_admission_v1 import object_sha
from .role_packet_domain_v1 import validate_packet
from .stroke_roles_v1 import checked_gray,foreground

POLICY=dict(version='source-owned-table-conflict/1.0',maximum_pixels=4000000,
    maximum_width_q95_to_q25=1.5,source_role=1,revised_role=255,
    reviewed_roles_immutable=True,table_role_promotions=False,geometry_changed=False)


def bind_evidence(gray,graph,raw_roles,regions):
    value=deepcopy({k:regions[k] for k in ('decisions','part_decisions','complete')})
    return dict(source_sha256=sha(gray),graph_sha256=object_sha(graph),
        raw_roles_sha256=sha(raw_roles),evidence_sha256=object_sha(value),regions=value)


def shared_consensus(ink,graph,witnesses,radii,ownership,selected):
    """All contributors must support a common grid, including at a shared seed.

    Rebuild the same one-pixel source ledger as source_ownership. An unrelated
    branch clears consensus; nearby table pixels never license a crossed part.
    """
    seeds=np.zeros(ink.shape,bool);bits=np.zeros(ink.shape,np.uint64)
    radius=np.full(ink.shape,np.inf,np.float32);work=0
    for number,item in enumerate(graph['proposals'],1):
        points=np.asarray(item['points_px'],float)
        lo=np.floor(points.min(0)).astype(int);hi=np.ceil(points.max(0)).astype(int)+1
        work+=int(np.prod(hi-lo))
        if work>40000000:raise ValueError('Shared source raster budget exceeded')
        mask=np.zeros(tuple((hi-lo)[::-1]),np.uint8)
        cv2.polylines(mask,[np.rint(points-lo).astype(np.int32)],False,255,1)
        region=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
        hit=(mask>0)&(ink[region]>0);old=seeds[region]
        value=np.uint64(sum(1<<index for index in witnesses.get(number,[]))) if number in radii else np.uint64(0)
        view=bits[region];view[hit&old]&=value;view[hit&~old]=value
        width=radius[region];width[hit]=np.minimum(width[hit],radii.get(number,0.))
        old[hit]=True
    _,labels=cv2.distanceTransformWithLabels((~seeds).astype(np.uint8),cv2.DIST_L2,5,
        labelType=cv2.DIST_LABEL_PIXEL)
    lookup=np.zeros(int(labels.max())+1,np.uint64);lookup[labels[seeds]]=bits[seeds]
    widths=np.zeros(len(lookup),np.float32);widths[labels[seeds]]=radius[seeds]
    common=lookup[labels]
    mask=selected & (common>0) & (ownership['distance']<=widths[labels]+math.sqrt(.5))
    yy,xx=np.nonzero(mask)
    return mask,[dict(point_px=[int(x),int(y)],common_grid_bits=int(common[y,x])) for y,x in zip(yy,xx)]


def reconcile(gray,graph,raw_roles,roles,evidence,*,authority):
    checked_gray(gray);validate_packet(graph,gray)
    if gray.size>POLICY['maximum_pixels']:raise ValueError('Table conflict pixel budget exceeded')
    if roles.shape!=gray.shape or roles.dtype!=np.uint8:raise ValueError('Aligned uint8 roles required')
    permitted=check_authority(gray,raw_roles,authority)
    regions=evidence['regions']
    if (evidence['source_sha256']!=sha(gray) or evidence['graph_sha256']!=object_sha(graph)
            or evidence['raw_roles_sha256']!=sha(raw_roles) or evidence['evidence_sha256']!=object_sha(regions)):
        raise ValueError('Table witnesses differ from exact source/graph/roles')
    if not regions.get('complete'):raise ValueError('Complete region evidence required')
    output=roles.copy()
    proof=dict(policy=POLICY.copy(),source_sha256=sha(gray),graph_sha256=object_sha(graph),
        raw_roles_sha256=sha(raw_roles),input_roles_sha256=sha(roles),decisions=[],
        pixels_withdrawn=0,source_pixels_erased=0,GT_used=False,complete=True)
    if not np.any(permitted & (roles==1)):
        proof['output_roles_sha256']=sha(output);return output,proof
    ink=foreground(gray);ownership,work=source_ownership(ink,graph['proposals'])
    proof['ownership_audit']=work
    if work.get('incomplete'):raise ValueError('Complete source ownership required')
    if ownership is None:
        proof['output_roles_sha256']=sha(output);return output,proof
    distance=cv2.distanceTransform(ink,cv2.DIST_L2,5)
    blocked={d['interval_id'] for d in regions.get('part_decisions',[])
        if d.get('guarded_candidate_pixels',0)>0}
    witnesses={}
    if len(regions['decisions'])>64:raise ValueError('Grid witness domain exceeds 64')
    for index,grid in enumerate(regions['decisions']):
        if (not grid['glyph_context']['supported'] or grid['table_veto_repeated_circles']
                or grid['table_veto_thick_enclosure']):continue
        stable=set(grid['stable_source_owner_numbers']) & set(grid['straight_source_owner_numbers'])
        for number in stable:
            item=graph['proposals'][number-1]
            if (item['id'] not in grid['interval_ids'] or item['id'] in blocked
                    or item.get('semantic_ownership_confirmed')):continue
            witnesses.setdefault(number,[]).append(index)
    nearest=ownership['owner'];radii={}
    for number,indexes in sorted(witnesses.items()):
        item=graph['proposals'][number-1]
        points=np.rint(item['points_px']).astype(int)
        samples=distance[points[:,1],points[:,0]];samples=samples[samples>0]
        if len(samples)<8:continue
        low,high=np.quantile(samples,[.25,.95])
        if high>POLICY['maximum_width_q95_to_q25']*low or not straight_source(item,low):continue
        radii[number]=float(low)
        selected=permitted & (roles==1) & (nearest==number)
        selected &= ownership['distance']<=low+math.sqrt(.5)
        count=int(selected.sum())
        if not count:continue
        output[selected]=255
        proof['decisions'].append(dict(interval_id=item['id'],owner_number=number,
            grid_witness_indices=indexes,source_index_interval=item['source_index_interval'],
            withdrawn_pixels=count,decision='automatic_PART_conflicts_with_own_text_grid_rule',
            radius_q25_px=float(low),radius_q95_px=float(high)))
    shared=permitted & (roles==1) & (nearest==-1)
    if shared.any() and radii:
        selected,records=shared_consensus(ink,graph,witnesses,radii,ownership,shared)
        output[selected]=255;proof['shared_source_consensus']=records
    proof.update(pixels_withdrawn=int(np.count_nonzero(output!=roles)),output_roles_sha256=sha(output),
        grid_evidence_sha256=object_sha(regions['decisions']))
    return output,proof
