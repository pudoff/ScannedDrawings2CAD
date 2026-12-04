"""Atomic source-interval transfer into unitless linear DIMENSION drafts.

Old entities are archived. Mixed straight models are clipped on their original
infinite line, never refitted. White extension gaps are not source ink claims.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import shutil
import cv2
import ezdxf
import numpy as np
from scipy.spatial import cKDTree
from .paired_linear_relations_v1 import produce,unit
from .paired_dimension_review_v1 import tags
from .cad_object_export_v2 import read_provenance,APPID as OBJECT_APPID,RECORD,_ownership
from .native_annotation_export_v1 import APPID,STYLE,attach,provenance,snapshot
from .residual_text_publication_v1 import proposals,consume_residual,literal,solid_rectangle
from .native_annotation_plan_v1 import polygon_mask
from .grid_role_revision_v1 import sha
from .part_admission_v1 import object_sha

ARCHIVE='DIMENSION_TRANSFER_SOURCE'
LAYER='DIMENSIONS_PAIRED_DRAFT'
POLICY=dict(version='paired-dimension-transfer/1.0',maximum_relations=64,source_tolerance_px=2.,
    tail_limit='one observed arrow length; whole collinear observed candidate only',
    mixed_native='one retained end of an original LINE only; otherwise abstain',
    old_entities='archive unchanged geometry, original layer recorded',
    retained_geometry='clip original model; never refit',literal_from='bound unchanged OCR, two native source readings',
    confidence_selects_text=False,physical_scale_confirmed=False,CAD_associative_to_contour=False,
    new_source_pixels=False,Web_admitted=False)


def ranges(indices):
    values=sorted(set(map(int,indices)));out=[]
    for i in values:
        if out and i==out[-1][1]+1:out[-1][1]=i
        else:out.append([i,i])
    return out


def subtract(interval,claims):
    low,high=map(int,interval)
    return ranges(i for i in range(low,high+1) if not any(a<=i<=b for a,b in claims))


def support_points(geometry,member):
    g=geometry[member['candidate_id']];base=g['source_index_interval'][0]
    lo,hi=member['source_index_interval'];q=np.asarray(g['support_points'],float)
    if not base<=lo<=hi<base+len(q):raise ValueError('Native interval outside observed source')
    return q[lo-base:hi-base+1]


def source_claims(packet,annotations,relation):
    geo={g['id']:g for g in packet['geometry']};heads={h['id']:h for h in annotations['heads']}
    selected={i:[list(geo[i]['source_index_interval'])] for i in relation['source_candidate_ids']}
    tails=[];gap=[];lengths=[]
    for bind in relation['named_bindings']:
        foot=np.asarray(relation['points_px'][bind['point_index']]);head=heads[bind['head_id']]
        tip=np.asarray(head['tip_px']);direction=unit(foot-tip)
        arrow=float(np.linalg.norm(np.asarray(head['polygon_px'])[1:].mean(0)-tip));lengths.append(arrow)
        gap.append(float(np.median([r['unobserved_extension_gap_px'] for r in bind['options']])))
        for identity in {r['extension_id'] for r in bind['options']}:
            q=np.asarray(geo[identity]['support_points']);t=(q-tip)@direction
            if t.min()<-arrow-1e-8:raise ValueError('Selected extension exceeds observed arrow tail domain')
            if t.min()<-2:tails.append(dict(head_id=head['id'],candidate_id=identity,
                overshoot_px=float(-t.min()),already_selected=True))
        for g in packet['geometry']:
            if g['id'] in selected or g['kind']!='line':continue
            q=np.asarray(g['support_points']);v=q-tip;t=v@direction
            if np.linalg.norm(v,axis=1).min()>2 or np.max(np.abs(v[:,0]*direction[1]-v[:,1]*direction[0]))>2:continue
            if not (t.max()<=2 and -arrow<=t.min()<-2):continue
            xy=np.rint(q).astype(int)
            if not np.isin(packet['roles'][xy[:,1],xy[:,0]],[2,3,255]).all():continue
            selected[g['id']]=[list(g['source_index_interval'])]
            tails.append(dict(head_id=head['id'],candidate_id=g['id'],overshoot_px=float(-t.min())))
    members=[dict(candidate_id=i,source_index_interval=interval) for i,rs in sorted(selected.items()) for interval in rs]
    return selected,members,dict(arrow_size_px=float(np.median(lengths)),extension_gap_px=float(np.median(gap)),
        extension_overshoot_px=float(np.median([t['overshoot_px'] for t in tails])) if tails else 0.,tails=tails)


def split_native(entity,proof,geometry,claims):
    kept=[];taken=[]
    for member in proof['source_members']:
        interval=member['source_index_interval'];rest=subtract(interval,claims.get(member['candidate_id'],[]))
        removed=subtract(interval,rest)
        kept.extend({**member,'source_index_interval':r} for r in rest)
        taken.extend({**member,'source_index_interval':r} for r in removed)
    if not taken:return None
    if proof['role'] not in (2,3,255) or entity.dxftype() not in ('LINE','LWPOLYLINE'):
        raise ValueError('Owned source touches protected or unsupported native model')
    result=dict(handle=entity.dxf.handle,original_layer=entity.dxf.layer,original_tags=tags(entity),
        original_proof=proof,taken=taken,retained=kept,retained_line=None)
    if not kept:return result
    if entity.dxftype()!='LINE':raise ValueError('Mixed nonlinear native model retained')
    a=np.asarray(entity.dxf.start);b=np.asarray(entity.dxf.end);vector=b-a;den=float(vector@vector)
    if den<=0:raise ValueError('Degenerate mixed native line')
    # Source points are in raster y-down, the entity model is y-up.
    height=geometry['_height']
    def project(members):
        q=np.concatenate([support_points(geometry,m) for m in members]);q=np.c_[q[:,0],height-1-q[:,1],np.zeros(len(q))]
        t=((q-a)@vector)/den
        deviation=np.linalg.norm(q-a-t[:,None]*vector,axis=1)
        if deviation.max()>max(2.,float(proof['fit_max_px'])+1e-7):raise ValueError('Retained source not supported by original native line')
        return t
    c=project(taken);k=project(kept);epsilon=1e-8
    if k.max()<=c.min()+epsilon:lo,hi=0.,min(1.,float(k.max()))
    elif k.min()>=c.max()-epsilon:lo,hi=max(0.,float(k.min())),1.
    else:raise ValueError('Mixed native interval is not a single retained end')
    if hi-lo<=epsilon:raise ValueError('No nondegenerate retained native model')
    result['retained_line']=[(a+lo*vector).tolist(),(a+hi*vector).tolist()]
    result['retained_parameter_interval']=[lo,hi]
    return result


def update_object(entity,proof):
    payload=json.dumps(proof,ensure_ascii=True,sort_keys=True,separators=(',',':'))
    entity.set_xdata(OBJECT_APPID,[(1000,proof['object_id']),(1000,proof['source_sha256']),
        (1000,hashlib.sha256(payload.encode('ascii')).hexdigest())])
    record=entity.get_extension_dict()[RECORD];record.clear()
    record.extend([(1,payload[i:i+240]) for i in range(0,len(payload),240)])


def create_dimension(document,relation,annotations,glyph,style,ledger_sha):
    h=glyph.shape[0];point=lambda p:(float(p[0]),h-1-float(p[1]))
    ys,xs=np.nonzero(glyph);center=[(xs.min()+xs.max())/2,(ys.min()+ys.max())/2]
    text=next(r for r in annotations['lines'] if r['id']==relation['ocr_line_ids'][0])
    baseline=unit(np.asarray(text['polygon_px'][1])-text['polygon_px'][0]);normal=np.array([-baseline[1],baseline[0]])
    text_height=max(1.,float(np.ptp(np.c_[xs,ys]@normal)+1))
    override=dict(dimlfac=1.,dimscale=1.,dimtxt=text_height,dimasz=style['arrow_size_px'],dimdec=2,
        dimtxsty=STYLE,dimlwd=13,dimlwe=13,dimpost='<>',dimblk='',dimsah=0,
        dimexo=style['extension_gap_px'],dimexe=style['extension_overshoot_px'],
        dimclrd=0,dimclre=0,dimclrt=0,dimtad=0)
    p=relation['points_px']
    native=document.modelspace().add_linear_dim(base=point(relation['placement_px']),p1=point(p[0]),p2=point(p[1]),
        text=text['raw'],angle=relation['axis_angle_deg_cad'],override=override,
        dxfattribs=dict(layer=LAYER,color=256,lineweight=-1))
    if relation['kind']=='aligned':native.dimension.dxf.dimtype=(native.dimension.dxf.dimtype&~7)|1
    native.set_location(point(center),leader=False,relative=False);native.render();entity=native.dimension
    record=dict(id='dimension-transfer/'+relation['id'],kind=relation['kind'],points_px=p,
        placement_px=relation['placement_px'],binding=deepcopy(annotations['binding']),
        observed_texts=[dict(ocr_line_id=text['id'],raw=text['raw'])],native_measurement=float(entity.get_measurement()),
        displayed_OCR_literal=text['raw'],display_is_literal_override=True,display_is_not_scale_calibration=True,
        physical_scale_confirmed=False,CAD_associative_to_contour=False,source_transfer_ledger_sha256=ledger_sha,
        source_relation_sha256=object_sha(relation),observed_style=style,
        status='automatic_unitless_dimension_draft_requires_review',visible=True)
    attach(entity,record);return entity,record


def transfer(baseline,target,packet,annotations,relations,*,geometry_report,owner_labels,residual,text_evidence,source_sha):
    baseline,target=Path(baseline),Path(target)
    if target.exists() or baseline.resolve()==target.resolve():raise FileExistsError(target)
    if object_sha(produce(packet,annotations))!=object_sha(relations):raise ValueError('Stale or foreign geometric relations')
    if len(relations['relations'])>POLICY['maximum_relations']:raise ValueError('Relation transfer budget')
    shape=packet['gray'].shape;working_sha=sha(packet['gray'])
    if owner_labels.shape!=shape or residual.shape!=shape or residual.dtype!=bool:raise ValueError('Aligned source ownership required')
    if geometry_report['source_sha256']!=working_sha or int(owner_labels.max())>len(geometry_report['objects']):
        raise ValueError('Native ownership frame differs')
    if np.any((owner_labels>0)&residual):raise ValueError('Native/residual source overlap')
    document=ezdxf.readfile(baseline)
    if document.units!=0:raise ValueError('Unitless native baseline required')
    geo={g['id']:g for g in packet['geometry']};geo['_height']=shape[0]
    objects=[]
    for label,row in enumerate(geometry_report['objects'],1):
        entity=document.entitydb.get(row['handle'])
        if entity is None:raise ValueError('Native source entity absent')
        proof=read_provenance(entity)
        if proof['source_sha256']!=working_sha or proof['object_id']!=row['object_id'] or proof['source_members']!=row['source_members']:
            raise ValueError('Native source range ledger differs from actual CAD')
        objects.append((label,entity,proof))
    candidates,_,_=proposals(packet,annotations,np.zeros(shape,bool));glyphs={r['line']['id']:r for r in candidates}
    native_text={}
    for entity in document.modelspace().query('TEXT MTEXT'):
        if not entity.has_xdata(APPID):continue
        proof=provenance(entity)
        if proof.get('ocr_line_id') in native_text:raise ValueError('Duplicate bound native text')
        native_text[proof.get('ocr_line_id')]=(entity,proof)
    prior={r['ocr_line_id']:r for r in text_evidence['decisions']}
    if text_evidence['source_pixel_sha256']!=working_sha:raise ValueError('Original text evidence belongs to another frame')
    plans=[];decisions=[]
    for relation in relations['relations']:
        decision=dict(relation_id=relation['id'],status='withheld',reason=None);decisions.append(decision)
        try:
            tid=relation['ocr_line_ids'][0]
            if tid not in glyphs or tid not in native_text:raise ValueError('Whole owned original glyphs unavailable')
            line=glyphs[tid]['line'];glyph=glyphs[tid]['mask'];entity,tproof=native_text[tid]
            raw=entity.dxf.text if entity.dxftype()=='TEXT' else entity.plain_text()
            if raw!=line['raw'] or tproof['raw']!=raw or tproof['polygon_px']!=line['polygon_px'] or tproof['binding']['source_pixel_sha256']!=working_sha:
                raise ValueError('Bound native text differs')
            evidence=prior.get(tid,{}).get('native_evidence',{})
            if (not prior.get(tid,{}).get('promoted') or not evidence.get('confirmed')
                    or not evidence.get('native_source_integrity_validated') or evidence.get('source_sha256')!=source_sha
                    or evidence.get('working_source_sha256')!=working_sha or evidence.get('ocr_line_id')!=tid
                    or literal(evidence.get('raw',''))!=literal(raw) or not evidence.get('context_stability',{}).get('confirmed')):
                raise ValueError('Original-resolution literal/context proof unavailable')
            claims,members,style=source_claims(packet,annotations,relation)
            foreign=np.zeros(shape,bool)
            for other in annotations['lines']:
                if other['id']!=tid:foreign|=polygon_mask(shape,other['polygon_px'])
            forbidden=foreign|np.isin(packet['roles'],[1,4,5,7,8,9])
            affected=[];native_mask=np.zeros(shape,bool)
            for label,old,proof in objects:
                plan=split_native(old,proof,geo,claims)
                if plan is None:continue
                affected.append(plan);ys,xs=np.nonzero(owner_labels==label)
                if plan['retained']:
                    taken=np.concatenate([support_points(geo,m) for m in plan['taken']])
                    kept=np.concatenate([support_points(geo,m) for m in plan['retained']])
                    p=np.c_[xs,ys];chosen=cKDTree(taken).query(p)[0]<cKDTree(kept).query(p)[0]-1e-9
                    native_mask[ys[chosen],xs[chosen]]=True
                else:native_mask[ys,xs]=True
            if np.any(native_mask&(forbidden|glyph)):raise ValueError('Native transfer would take protected source pixels')
            _,body,_=_ownership(packet['gray'],dict(objects=[dict(source_members=members)]),packet['geometry'],forbidden|glyph)
            headmask=np.zeros(shape,np.uint8)
            for identity in relation['head_ids']:
                head=next(h for h in annotations['heads'] if h['id']==identity)
                cv2.fillPoly(headmask,[np.rint(head['polygon_px']).astype(np.int32)],1)
            ink=cv2.threshold(packet['gray'],0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]>0
            headmask=(headmask>0)&ink
            claim=body|headmask|glyph|native_mask
            if np.any(claim&forbidden):raise ValueError('Claim touches a foreign annotation or known competing role')
            if np.any(claim&(owner_labels>0)&~native_mask):raise ValueError('Claim touches another native owner or retained source')
            if np.any(claim&~((owner_labels>0)|residual)):raise ValueError('Claim touches previously consumed annotation or absent ink')
            residual_mask=claim&residual
            plans.append(dict(relation=relation,claims=claims,style=style,affected=affected,glyph=glyph,
                text_handle=entity.dxf.handle,text_evidence=evidence,native_mask=native_mask,
                residual_mask=residual_mask,claim=claim,decision=decision))
        except ValueError as error:decision['reason']=str(error)
    overlap=set()
    for i,a in enumerate(plans):
        for j,b in enumerate(plans[:i]):
            if np.any(a['claim']&b['claim']) or {p['handle'] for p in a['affected']}&{p['handle'] for p in b['affected']}:
                overlap.update([i,j])
    accepted=[]
    for i,p in enumerate(plans):
        if i in overlap:p['decision']['reason']='Competing source transfer claims'
        else:accepted.append(p)
    ledger=[];dimensions=[];total=np.zeros(shape,bool);native_total=np.zeros(shape,bool)
    if accepted:
        if ARCHIVE in document.layers or LAYER in document.layers:raise ValueError('Dimension transfer layer collision')
        document.layers.new(ARCHIVE,dxfattribs={'plot':0}).off()
        document.layers.new(LAYER,dxfattribs={'color':7,'lineweight':13})
        for plan in accepted:
            archived=[];retained=[]
            for change in plan['affected']:
                old=document.entitydb[change['handle']]
                if change['retained']:
                    new=old.copy();document.modelspace().add_entity(new)
                    new.dxf.start=change['retained_line'][0];new.dxf.end=change['retained_line'][1]
                    proof={**deepcopy(change['original_proof']),'source_members':change['retained'],
                        'object_id':'retained-native/'+object_sha([change['handle'],change['retained']])[:24],
                        'interval_transfer':dict(original_handle=change['handle'],original_layer=change['original_layer'],
                            original_proof_sha256=object_sha(change['original_proof']),model_refitted=False,
                            retained_parameter_interval=change['retained_parameter_interval'])}
                    update_object(new,proof);retained.append(dict(handle=new.dxf.handle,proof=proof,
                        start=change['retained_line'][0],end=change['retained_line'][1]))
                old.dxf.layer=ARCHIVE;archived.append(dict(handle=change['handle'],original_layer=change['original_layer'],
                    taken=change['taken'],retained=change['retained']))
            text=document.entitydb[plan['text_handle']];original_text_layer=text.dxf.layer;text.dxf.layer=ARCHIVE
            record=dict(relation_id=plan['relation']['id'],source_pixel_sha256=working_sha,source_sha256=source_sha,
                claims=plan['claims'],archived=archived,retained_native=retained,text_handle=text.dxf.handle,
                original_text_layer=original_text_layer,native_source_pixels=int(plan['native_mask'].sum()),
                residual_source_pixels=int(plan['residual_mask'].sum()),source_mask_sha256=sha(plan['claim']),
                residual_mask_sha256=sha(plan['residual_mask']),native_mask_sha256=sha(plan['native_mask']),
                original_text_proof=plan['text_evidence'],style=plan['style'],gap_is_not_claimed_ink=True)
            dim,proof=create_dimension(document,plan['relation'],annotations,plan['glyph'],plan['style'],object_sha(record))
            record['dimension_handle']=dim.dxf.handle;record['dimension_proof']=proof
            ledger.append(record);dimensions.append(dim.dxf.handle);total|=plan['residual_mask'];native_total|=plan['native_mask']
            plan['decision'].update(status='transferred_visible_unitless_draft',reason=None,dimension_handle=dim.dxf.handle)
        consume_residual(document,total,shape);document.saveas(target)
    else:shutil.copyfile(baseline,target)
    again=ezdxf.readfile(target);audit=again.audit()
    if audit.errors or audit.fixes:raise ValueError('Transferred DXF requires repair')
    for record in ledger:
        entity=again.entitydb[record['dimension_handle']]
        if provenance(entity)!=record['dimension_proof'] or not entity.dxf.geometry:raise ValueError('Native dimension/proof changed')
        if again.layers.get(entity.dxf.layer).is_off():raise ValueError('Transferred dimension not visible')
        for r in record['retained_native']:
            entity=again.entitydb[r['handle']]
            if list(entity.dxf.start)!=r['start'] or list(entity.dxf.end)!=r['end'] or read_provenance(entity)!=r['proof']:
                raise ValueError('Retained native model was refitted or changed')
    return dict(schema_version='paired-dimension-transfer/1.0',policy=POLICY,decisions=decisions,ledger=ledger,
        new_visible_dimensions=len(dimensions),source_pixel_sha256=working_sha,
        transferred_native_pixels=int(native_total.sum()),consumed_residual_pixels=int(total.sum()),
        residual_mask_sha256=sha(total),native_mask_sha256=sha(native_total),
        audit_errors=0,audit_fixes=0,physical_units_confirmed=False,Web_updated=False),total,native_total
