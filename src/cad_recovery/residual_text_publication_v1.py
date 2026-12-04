"""Publish unchanged hidden OCR only from isolated whole residual glyphs.

No reference text, nominal dimensions, model choice, polygon expansion, carrier
erasure or geometry fitting. Native rereading is supplied as a source-bound
callback. Existing visible text and all non-raster CAD entities are retained.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import unicodedata
import cv2
import ezdxf
import numpy as np
from .native_annotation_plan_v1 import compile_annotations, polygon_mask
from .native_annotation_export_v1 import APPID, provenance, snapshot
from .experimental_export_v1 import _solids
from .grid_role_revision_v1 import sha
from .part_admission_v1 import object_sha
from .demo_export_v1 import merged_runs

POLICY=dict(version='residual-text-publication/1.0',maximum_texts=10000,maximum_native_queries=256,
    glyph_crop_padding_working_px=2,minimum_literal_characters=2,
    minimum_parallel_carrier_heights=1.,maximum_parallel_carrier_thickness_heights=.2,
    maximum_straight_component_heights=2.,maximum_straight_error_px=1.,
    minimum_spatial_gap_px=1,carrier_components_consumed=False,polygons_changed=False,
    raw_text_changed=False,confidence_used_to_choose=False,automatic_Web_admission=False)


def literal(raw):
    return ' '.join(unicodedata.normalize('NFC',raw).split())


def shape_veto(points_by_component, unit):
    """Reject line-like carriers among proposed glyphs, never label by string."""
    unit=np.asarray(unit,float);unit=unit/np.linalg.norm(unit);normal=np.array([-unit[1],unit[0]])
    heights=[float(np.ptp(p@normal)+1) for p in points_by_component]
    height=float(np.median([h for h in heights if h>2])) if any(h>2 for h in heights) else 0.
    if height<=2:return 'no_two_dimensional_glyph_support'
    for p,h in zip(points_by_component,heights):
        width=float(np.ptp(p@unit)+1)
        if width>=height*POLICY['minimum_parallel_carrier_heights'] and h<=height*POLICY['maximum_parallel_carrier_thickness_heights']:
            return 'parallel_carrier_inside_claim'
        if len(p)>=3:
            centre=p.mean(0);_,_,vectors=np.linalg.svd(p-centre,full_matrices=False);u=vectors[0]
            t=(p-centre)@u;error=np.linalg.norm(p-centre-t[:,None]*u,axis=1)
            if np.ptp(t)>=height*POLICY['maximum_straight_component_heights'] and error.max()<=POLICY['maximum_straight_error_px']:
                return 'long_straight_carrier_inside_claim'
    return None


def foreign_glyph_intersection(points,rows,identity):
    low=np.floor(points.min(0)).astype(int);high=np.ceil(points.max(0)).astype(int)+1
    local_points=(points-low).astype(int);w,h=high-low
    for row in rows:
        if row['line']['id']==identity:continue
        polygon=np.asarray(row['line']['polygon_px'],float)
        if (polygon.max(0)<low).any() or (polygon.min(0)>=high).any():continue
        mask=np.zeros((h,w),np.uint8)
        cv2.fillConvexPoly(mask,np.rint(polygon-low).astype(np.int32),1)
        if mask[local_points[:,1],local_points[:,0]].any():return True
    return False


def proposals(packet,annotations,protected):
    gray,roles=packet['gray'],packet['roles']
    if (gray.dtype!=np.uint8 or gray.ndim!=2 or gray.size>4000000 or roles.dtype!=np.uint8
            or roles.shape!=gray.shape or protected.dtype!=bool or protected.shape!=gray.shape):
        raise ValueError('Aligned bounded working source/protection required')
    old=compile_annotations(packet,annotations)
    if len(old['text'])>POLICY['maximum_texts']:raise ValueError('Text publication input budget')
    raw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    _,labels,stats,_=cv2.connectedComponentsWithStats(raw,connectivity=8)
    claims=Counter(i for row in old['text'] for i in row['full_components'])
    decisions=[];accepted=[]
    for row in old['text']:
        line=row['line'];identity=line['id'];reason=None
        if row['visible']:reason='prior_visible_locked'
        elif row['consumed_by_dimension']:reason='dimension_text_locked'
        elif row['orientation_uncertain']:reason='orientation_unconfirmed'
        elif row['conflict']:reason='known_nontext_role'
        elif not row['full_components']:reason='no_whole_glyph_components'
        elif len(literal(line['raw']))<POLICY['minimum_literal_characters']:reason='ambiguous_single_character'
        elif any(claims[i]!=1 for i in row['full_components']):reason='competing_full_component_claim'
        owned=np.isin(labels,row['full_components']) if reason is None else None
        if reason is None and np.any(owned&(protected|old['replacement'])):
            reason='protected_or_existing_annotation_claim'
        if reason is None and np.any(owned&np.isin(roles,[1,2,3,4,5,7,8,9])):
            reason='known_nontext_role'
        points=[];box=None
        if reason is None:
            for component in row['full_components']:
                x,y,w,h,_=map(int,stats[component]);yy,xx=np.nonzero(labels[y:y+h,x:x+w]==component)
                points.append(np.c_[xx+x,yy+y].astype(float))
            reason=shape_veto(points,np.asarray(line['polygon_px'][1])-line['polygon_px'][0])
            if reason is None and foreign_glyph_intersection(np.concatenate(points),old['text'],identity):
                reason='foreign_OCR_intersects_claimed_glyph'
        if reason is None:
            p=np.concatenate(points);pad=POLICY['glyph_crop_padding_working_px']
            low=np.maximum(0,np.floor(p.min(0)).astype(int)-pad)
            high=np.minimum(gray.shape[::-1],np.ceil(p.max(0)).astype(int)+pad+1)
            box=[*map(int,low),*map(int,high)]
            selected=labels[box[1]:box[3],box[0]:box[2]]
            foreign=(selected!=0)&~np.isin(selected,row['full_components'])
            if foreign.any():reason='glyph_crop_contains_foreign_component'
            elif any(x==0 or y==0 or x+w==gray.shape[1] or y+h==gray.shape[0]
                    for x,y,w,h,_ in stats[row['full_components']]):reason='source_boundary_censored_glyph'
        decision=dict(ocr_line_id=identity,raw=line['raw'],reason=reason or 'eligible_for_native_reread',
            full_components=list(row['full_components']),partial_components=list(row['partial_components']),
            promoted=False,glyph_box_working_px=box)
        decisions.append(decision)
        if reason is None:
            accepted.append(dict(line=deepcopy(line),mask=owned,decision=decision,
                mask_sha256=sha(owned),source_sha256=sha(gray)))
    if len(accepted)>POLICY['maximum_native_queries']:
        for item in accepted:item['decision']['reason']='native_query_budget_no_publication'
        accepted=[]
    return accepted,decisions,old


def solid_rectangle(entity,shape):
    h,w=shape
    vertices=np.array([getattr(entity.dxf,'vtx'+str(i)) for i in range(4)],float)
    xy=vertices[:,:2];low=xy.min(0);high=xy.max(0)
    bounds=np.array([low[0]+.5,h-.5-high[1],high[0]+.5,h-.5-low[1]])
    rounded=np.rint(bounds).astype(int);l,t,r,b=map(int,rounded)
    corners={(low[0],low[1]),(low[0],high[1]),(high[0],low[1]),(high[0],high[1])}
    if (not np.allclose(bounds,rounded,atol=1e-7,rtol=0) or not np.allclose(vertices[:,2],0)
            or set(map(tuple,xy))!=corners or not 0<=l<r<=w or not 0<=t<b<=h):
        raise ValueError('Axis-aligned source pixel SOLID required')
    return l,t,r,b


def consume_residual(document,mask,shape):
    """Split only touched source rectangles; all other handles stay intact."""
    if mask.dtype!=bool or mask.shape!=shape:raise ValueError('Aligned explicit glyph mask required')
    model=document.modelspace();covered=np.zeros(shape,bool);work=[]
    for entity in model.query('SOLID'):
        layer=document.layers.get(entity.dxf.layer)
        if layer.is_off() or layer.is_frozen() or entity.dxf.get('invisible',0):continue
        l,t,r,b=solid_rectangle(entity,shape)
        if not mask[t:b,l:r].any():continue
        if covered[t:b,l:r].any():raise ValueError('Overlapping visible source rectangles')
        covered[t:b,l:r]=True;work.append((entity,l,t,r,b))
    if np.any(mask&~covered):raise ValueError('Claim not entirely in actual visible residual SOLIDs')
    for entity,l,t,r,b in work:
        layer=entity.dxf.layer;model.delete_entity(entity)
        for left,top,right,bottom in merged_runs(~mask[t:b,l:r]):
            x0,x1=l+left-.5,l+right-.5;y0,y1=shape[0]-.5-(t+bottom),shape[0]-.5-(t+top)
            model.add_solid([(x0,y0),(x1,y0),(x0,y1),(x1,y1)],dxfattribs={'layer':layer})
    if 'ANNOTATION_SOURCE_REVIEW' not in document.layers:raise ValueError('Existing annotation source layer required')
    if not document.layers.get('ANNOTATION_SOURCE_REVIEW').is_off():raise ValueError('Source review layer must stay hidden')
    _solids(model,mask,shape[0],'ANNOTATION_SOURCE_REVIEW')


def update_provenance(entity,data):
    payload=json.dumps(data,ensure_ascii=True,sort_keys=True,separators=(',',':'))
    entity.set_xdata(APPID,[(1000,data['id']),(1000,hashlib.sha256(payload.encode('ascii')).hexdigest())])
    record=entity.get_extension_dict()[APPID];record.clear()
    record.extend([(1,payload[i:i+240]) for i in range(0,len(payload),240)])


def publish(baseline,target,packet,annotations,*,protected,geometry_owned,residual,native_reread):
    baseline,target=Path(baseline),Path(target)
    if target.exists() or baseline.resolve()==target.resolve():raise FileExistsError(target)
    shape=packet['gray'].shape
    for mask in (geometry_owned,residual):
        if mask.dtype!=bool or mask.shape!=shape:raise ValueError('Aligned existing ownership required')
    document=ezdxf.readfile(baseline)
    if document.units!=0:raise ValueError('Unitless source-bound CAD required')
    candidates,decisions,old=proposals(packet,annotations,protected)
    by_id={}
    for entity in document.modelspace().query('TEXT MTEXT'):
        if entity.has_xdata(APPID):
            proof=provenance(entity);identity=proof.get('ocr_line_id')
            if identity in by_id:raise ValueError('Duplicate native OCR entity')
            if identity is not None:by_id[identity]=(entity,proof)
    added=np.zeros(shape,bool);promoted=[];snapshots={}
    for item in candidates:
        line=item['line'];decision=item['decision'];identity=line['id'];owned=item['mask']
        if np.any(owned&(geometry_owned|added|~residual)):
            decision['reason']='actual_native_or_residual_owner_conflict';continue
        if identity not in by_id:decision['reason']='no_existing_native_text';continue
        entity,proof=by_id[identity];layer=document.layers.get(entity.dxf.layer)
        raw=entity.dxf.text if entity.dxftype()=='TEXT' else entity.plain_text()
        if (proof['binding']['source_pixel_sha256']!=sha(packet['gray']) or proof['raw']!=line['raw']
                or raw!=line['raw'] or proof['polygon_px']!=line['polygon_px']):
            raise ValueError('Existing native OCR/source binding differs')
        if not layer.is_off() or entity.dxf.get('invisible',0):
            decision['reason']='not_a_layer_hidden_native_text';continue
        evidence=native_reread(line,decision['glyph_box_working_px'],item['source_sha256'])
        decision['native_evidence']=evidence
        if (not evidence.get('confirmed') or evidence.get('native_source_integrity_validated') is not True
                or evidence.get('working_source_sha256')!=item['source_sha256']
                or evidence.get('ocr_line_id')!=identity or literal(evidence.get('raw',''))!=literal(line['raw'])):
            decision['reason']='native_original_reading_not_confirmed';continue
        current=snapshot(entity);snapshots[entity.dxf.handle]=current
        entity.dxf.layer='TEXT_DRAFT'
        actual=document.layers.get('TEXT_DRAFT')
        if actual.is_off() or actual.is_frozen():raise ValueError('Existing TEXT_DRAFT layer must be visible')
        updated={**proof,'visible':True,'reason':None,'residual_text_publication':dict(
            version=POLICY['version'],source_mask_sha256=item['mask_sha256'],source_pixels=int(owned.sum()),
            partial_components_preserved=decision['partial_components'],native_evidence=evidence,
            baseline_reason=proof['reason'],semantic_quality_approved=False)}
        update_provenance(entity,updated);added|=owned;promoted.append(entity.dxf.handle)
        decision.update(reason='whole_residual_glyphs_native_confirmed',promoted=True,handle=entity.dxf.handle)
    if promoted:
        consume_residual(document,added,shape);document.saveas(target)
    else:shutil.copyfile(baseline,target)
    again=ezdxf.readfile(target);audit=again.audit()
    if audit.errors or audit.fixes:raise ValueError('Published text DXF requires repair')
    for handle,before in snapshots.items():
        now=snapshot(again.entitydb[handle]);expected={**before,'layer':'TEXT_DRAFT'}
        if now!=expected or not provenance(again.entitydb[handle])['visible']:
            raise ValueError('Published text raw/geometry/font differs')
    return dict(schema_version='residual-text-publication/1.0',policy=POLICY,decisions=decisions,
        promoted_handles=promoted,added_pixels=int(added.sum()),added_mask_sha256=sha(added),
        source_pixel_sha256=sha(packet['gray']),baseline_dxf_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        dxf_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),raw_texts_changed=False,
        geometry_recomputed=False,baseline_protection_changed=False,reference_text_used_in_inference=False,
        audit_errors=0,audit_fixes=0,Web_updated=False),added
