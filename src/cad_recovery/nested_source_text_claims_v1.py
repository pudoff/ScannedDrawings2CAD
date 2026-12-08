"""Read-only, source-set-qualified ownership aliases for clipped OCR fragments."""
from collections import Counter,defaultdict
from copy import deepcopy
from dataclasses import dataclass,fields
import cv2,numpy as np
from .native_annotation_plan_v1 import compile_annotations,polygon_mask
from .grid_role_revision_v1 import sha as pixel_sha
from .part_admission_v1 import object_sha

SCHEMA='nested-source-text-claims/1.0'
EPS=1e-8


@dataclass(frozen=True)
class Limits:
    pixels:int=4194304
    lines:int=256
    pairs:int=20000
    groups:int=128


class Incomplete(RuntimeError):pass


def need(v,m):
    if not v:raise ValueError(m)


def context_sha(packet,annotations,ownership,metadata):
    return object_sha(dict(gray=pixel_sha(packet['gray']),roles=pixel_sha(packet['roles']),
       geometry=packet['geometry'],summary=packet.get('summary'),annotations=annotations,
       ownership=dict(dtype=str(ownership.dtype),shape=list(ownership.shape),sha256=pixel_sha(ownership)),
       geometry_metadata=metadata))


def projection(plan):
    return [dict(id=r['line']['id'],raw=r['line']['raw'],polygon_px=r['line']['polygon_px'],
        full_components=r['full_components'],partial_components=r['partial_components'],
        conflict=bool(r['conflict']),orientation_uncertain=bool(r['orientation_uncertain']),
        consumed_by_dimension=bool(r['consumed_by_dimension']),visible=bool(r['visible']),reason=r['reason'])
        for r in plan['text']]


def analyze(packet,annotations,ownership,metadata,*,expected_context_sha256,
            limits=Limits(),cancelled=lambda:False):
    for f in fields(Limits):
        value=getattr(limits,f.name)
        need(type(value) is int and 0<=value<=getattr(Limits(),f.name),'Limits only decrease')
    gray,roles=packet['gray'],packet['roles']
    need(gray.ndim==2 and gray.dtype==np.uint8 and gray.size<=limits.pixels,'Bounded grayscale source required')
    need(roles.shape==gray.shape and roles.dtype==np.uint8,'Exact role/source frame required')
    need(len(annotations['lines'])<=limits.lines and len({r['id'] for r in annotations['lines']})==len(annotations['lines']),'Bounded unique OCR observations required')
    need(context_sha(packet,annotations,ownership,metadata)==expected_context_sha256,'Full source/observations/geometry context stale')
    need(ownership.shape==gray.shape and np.issubdtype(ownership.dtype,np.integer) and ownership.min()>=0,'Exact integer geometry ownership frame required')
    need(metadata['source_sha256']==pixel_sha(gray)==annotations['binding']['source_pixel_sha256'] and
         metadata['size_px']==list(gray.shape[::-1]) and metadata['coordinate_system']=='working_raster_pixel_centres_y_up','Source pixel binding differs')
    need(metadata['input_to_export']==[[1,0,0],[0,-1,gray.shape[0]-1],[0,0,1]],'Geometry ownership coordinate frame differs')
    need(int(ownership.max())<=len(metadata['objects']),'Geometry index outside source object table')
    hist=np.bincount(ownership.reshape(-1).astype(np.int64),minlength=len(metadata['objects'])+1)
    need(all(int(hist[i+1])==row['replaced_ink_pixels'] for i,row in enumerate(metadata['objects'])),'Geometry ownership/object counts differ')
    if cancelled():raise Incomplete('Cancelled')
    before=compile_annotations(packet,annotations);old=projection(before);lookup={r['id']:r for r in old}
    _,binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    _,labels,stats,centers=cv2.connectedComponentsWithStats(binary,connectivity=8)
    owned=np.bincount(labels[(binary>0)&(ownership>0)],minlength=len(stats))
    claims=defaultdict(set)
    for row in old:
        for component in row['full_components']:claims[component].add(row['id'])
    parents={};fragments={};parent_holds={}
    for row in old:
        ident=row['id'];full=set(row['full_components']);partial=set(row['partial_components'])
        if row['consumed_by_dimension']:continue
        if not row['visible'] and full and partial and not row['orientation_uncertain']:
            fragments[ident]=row
        reasons=[]
        if not full:reasons.append('no_whole_source_components')
        if partial:reasons.append('parent_has_partial_source_components')
        if row['conflict']:reasons.append('parent_has_known_nontext_role_conflict')
        if row['orientation_uncertain']:reasons.append('parent_orientation_uncertain')
        if '\n' in row['raw'] or '\r' in row['raw']:reasons.append('parent_not_single_line')
        if full and any(owned[c]>0 for c in full):reasons.append('parent_has_actual_baseline_geometry_owner')
        p=np.asarray(row['polygon_px'],float);direction=p[1]-p[0]
        if direction@direction<=EPS*EPS:reasons.append('parent_has_degenerate_baseline')
        order=sorted(full,key=lambda c:float(centers[c]@direction))
        positions=[float(centers[c]@direction) for c in order]
        if any(b-a<=EPS for a,b in zip(positions,positions[1:])):reasons.append('parent_component_order_ambiguous')
        if reasons:parent_holds[ident]=reasons
        else:parents[ident]=dict(row=row,order=order,direction=direction)
    def relation(fragment,parent):
        a,b=fragment,parent['row'];raw,whole=a['raw'],b['raw']
        if not (0<len(raw)<len(whole)):return None
        full=set(a['full_components']);partial=set(a['partial_components']);union=full|partial
        if not union<set(b['full_components']):return None
        q=np.asarray(a['polygon_px'],float);d=q[1]-q[0]
        if float(d@parent['direction'])<=EPS:return None
        order=parent['order'];k=len(union);m=len(partial);modes=[]
        if whole.startswith(raw) and set(order[:k])==union and set(order[k-m:k])==partial:
            modes.append('prefix')
        if whole.endswith(raw) and set(order[-k:])==union and set(order[-k:-k+m])==partial:
            modes.append('suffix')
        if len(modes)!=1:return None
        return dict(fragment_id=a['id'],parent_id=b['id'],literal_relation=modes[0],
           fragment_full_components=a['full_components'],fragment_cut_components=a['partial_components'],
           parent_full_components=b['full_components'],ordered_parent_components=order,
           geometry_owned_parent_pixels=0,raw_strings_unchanged=True)
    rows=sorted(old,key=lambda r:r['id']);relations=[];pairs=0
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            pairs+=1
            if pairs>limits.pairs:raise Incomplete('Source observation pair budget')
            if cancelled():raise Incomplete('Cancelled')
            for short,long in [(a,b),(b,a)]:
                if short['id'] not in fragments or long['id'] not in parents:continue
                result=relation(short,parents[long['id']])
                if result is not None:relations.append(result)
    domains=defaultdict(list)
    for item in relations:domains[item['fragment_id']].append(item['parent_id'])
    groups=[]
    for parent_id in sorted({r['parent_id'] for r in relations}):
        possible=[r for r in relations if r['parent_id']==parent_id]
        ambiguous=sorted(r['fragment_id'] for r in possible if len(domains[r['fragment_id']])!=1)
        fragments_here={r['fragment_id'] for r in possible if len(domains[r['fragment_id']])==1}
        foreign=sorted({ident for c in lookup[parent_id]['full_components'] for ident in claims[c]}-{parent_id}-fragments_here)
        reasons=[]
        if ambiguous:reasons.append('fragment_has_multiple_complete_parents')
        if foreign:reasons.append('foreign_or_unqualified_full_component_claim')
        if not fragments_here:reasons.append('no_unique_fragment_claim')
        if len(groups)>=limits.groups:raise Incomplete('Nested source group budget')
        groups.append(dict(parent_id=parent_id,fragment_ids=sorted(fragments_here),relations=possible,
            ambiguous_fragment_ids=ambiguous,foreign_claim_ids=foreign,reasons=reasons,provisional_qualified=not reasons))
    selected=[g for g in groups if g['provisional_qualified']]
    suppressed=sorted({ident for g in selected for ident in g['fragment_ids']})
    derived={**annotations,'lines':[deepcopy(r) for r in annotations['lines'] if r['id'] not in suppressed]}
    after=compile_annotations(packet,derived) if suppressed else before
    revised=projection(after);new={r['id']:r for r in revised}
    parent_ids={g['parent_id'] for g in selected};issues=[]
    for row in old:
        ident=row['id']
        if ident in suppressed:
            if row['visible'] or row['consumed_by_dimension']:issues.append('prior_visible_or_dimension_reading_suppressed')
            continue
        if ident not in new:issues.append('unrelated_reading_lost');continue
        if ident in parent_ids:
            if not new[ident]['visible']:issues.append('complete_parent_still_not_visible_after_single_claim_normalization')
            # Only visibility/reason may change; all source/glyph/role flags are exact.
            keep=lambda r:{k:v for k,v in r.items() if k not in ('visible','reason')}
            if keep(row)!=keep(new[ident]):issues.append('parent_source_or_geometry_flags_changed')
        elif row!=new[ident]:issues.append('unaffected_plan_changed')
    if context_sha(packet,annotations,ownership,metadata)!=expected_context_sha256:raise ValueError('Readonly analysis changed source context')
    if cancelled():raise Incomplete('Cancelled')
    qualified=bool(selected) and not issues
    return dict(schema_version=SCHEMA,complete=True,input_context_sha256=expected_context_sha256,
        before_plan=old,proposed_after_plan=revised,groups=groups,source_pair_checks=pairs,
        provisional_suppressed_claim_ids=suppressed,
        qualified_parent_ids=sorted(parent_ids) if qualified else [],
        qualified_suppressed_claim_ids=suppressed if qualified else [],
        actual_base_compiler_calls=1+int(bool(suppressed)),whole_context_hold_reasons=sorted(set(issues)),source_bank_sha256=object_sha(annotations['lines']),
        source_bank_observations=deepcopy(annotations['lines']),
        derived_ownership_claim_ids=[r['id'] for r in derived['lines']],
        old_visible_readings_preserved=not issues,source_masks_or_roles_or_geometry_modified=False,
        semantic_ownership_confirmed=False,CAD_patch_authorized=False,
        native_source_literal_verified=False,new_NN_OCR_fit_training_CADwrites=0,production_admitted=False)
