"""Whole CIRCLE only from a unique observed source cycle between fitted sectors.

No missing pixels or geometric bridges are manufactured. Automatic arrow ink
may be read as evidence, but remains protected and owned by its prior source.
"""
from collections import Counter,defaultdict
from copy import deepcopy
import math
import cv2
import numpy as np
from .anchored_curve_fit_v1 import circle_solution
from .cad_primitive_fit_v2 import checked,POLICY as FIT
from .cad_object_assembly_v1 import compact
from .closed_primitive_cycle_v1 import ledger
from .part_admission_v1 import object_sha
from .grid_role_revision_v1 import sha
from .continued_interval_support_v1 import checkpoint

POLICY=dict(version='source-family-cycle/1.0',maximum_points=2000000,maximum_objects=16384,
    maximum_families=256,maximum_route_work=2000000,parameter_error_px=FIT['max_px'],
    unique_paths='all strictly angular-monotonic observed source paths',new_source_edges=0,
    protected_ink_erasure=False,semantic_role_claimed=False)


def edge(a,b):return tuple(sorted((tuple(map(int,a)),tuple(map(int,b)))))


def head_context(gray,heads,hard_protected):
    if gray.dtype!=np.uint8 or gray.ndim!=2 or hard_protected.dtype!=bool or hard_protected.shape!=gray.shape:
        raise ValueError('Aligned source and hard protection required')
    mask=np.zeros_like(gray,bool);_,ink=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    accepted=[]
    for head in heads:
        if head.get('reviewer') or head.get('evidence_mode') in ('user_reviewed_draft','agent_reviewed_draft'):continue
        p=np.asarray(head.get('polygon_px',[]),float)
        if p.shape!=(3,2) or not np.isfinite(p).all() or (p<0).any() or (p[:,0]>=gray.shape[1]).any() or (p[:,1]>=gray.shape[0]).any():continue
        area=np.zeros_like(gray);cv2.fillPoly(area,[np.rint(p).astype(np.int32)],255)
        selected=area>0;size=int(selected.sum())
        if not 3<=size<=4096 or np.mean(ink[selected]>0)<.7:continue
        mask|=selected;accepted.append(head['id'])
    mask &= ~hard_protected
    return dict(source_sha256=sha(gray),head_observations_sha256=object_sha(heads),mask=mask,
        mask_sha256=sha(mask.astype(np.uint8)),head_ids=accepted,kind='automatic_working_heads_read_only')


def unique_route(graph,coordinates,center,radius,p,q,blocked,audit):
    if p==q:return [p],None
    start=math.atan2(p[1]-center[1],p[0]-center[0])
    span=(math.atan2(q[1]-center[1],q[0]-center[0])-start)%(2*math.pi)
    radial=np.abs(np.linalg.norm(coordinates-center,axis=1)-radius)
    theta=(np.arctan2(coordinates[:,1]-center[1],coordinates[:,0]-center[0])-start)%(2*math.pi)
    selected=(radial<=FIT['max_px'])&(theta<=span+1e-9)
    nodes={tuple(map(int,row)):float(t) for row,t in zip(coordinates[selected],theta[selected])
        if not blocked[int(row[1]),int(row[0])]}
    if p not in nodes or q not in nodes:return None,'blocked_or_absent_endpoint'
    counts={p:1};parent={}
    for node in sorted(nodes,key=nodes.get):
        checkpoint('source_circle_route')
        if node not in counts:continue
        for nxt in graph[node]:
            audit['route_work']+=1
            if audit['route_work']>POLICY['maximum_route_work']:raise ValueError('Source circle route budget')
            if nxt in nodes and nodes[nxt]>nodes[node]+1e-12:
                if nxt not in counts:parent[nxt]=node
                counts[nxt]=min(2,counts.get(nxt,0)+counts[node])
    if counts.get(q,0)!=1:return None,'absent_or_ambiguous_source_route'
    path=[q]
    while path[-1]!=p:path.append(parent[path[-1]])
    return path[::-1],None


def members_for(tokens,lookup):
    by_id=defaultdict(list)
    for identity,index in tokens:by_id[identity].append(index)
    output=[]
    for identity,indices in sorted(by_id.items()):
        candidate=lookup[identity];runs=[]
        for i in sorted(indices):
            if runs and i==runs[-1][-1]+1:runs[-1].append(i)
            else:runs.append([i])
        for run in runs:
            output.append(dict(candidate_id=identity,source_observation_id=candidate.get('source_observation_id',candidate['path_id']),
                path_id=candidate['path_id'],source_index_interval=[run[0],run[-1]+1],
                interval_ids=candidate.get('interval_ids',[]),graph_interval_scope='parent_candidate_references',graph_interval_ranges=[]))
    return output


def apply(assembly,gray,geometry,*,roles,protected,context=None):
    if gray.dtype!=np.uint8 or gray.ndim!=2 or gray.size>4000000 or roles.shape!=gray.shape or roles.dtype!=np.uint8 or protected.shape!=gray.shape or protected.dtype!=bool:
        raise ValueError('Aligned bounded source-circle input required')
    before=object_sha(assembly);result=deepcopy(assembly);objects=result['objects']
    if len(objects)>POLICY['maximum_objects']:raise ValueError('Source circle object budget')
    readonly=np.zeros_like(gray,bool)
    if context is not None:
        if (context.get('kind')!='automatic_working_heads_read_only' or context['source_sha256']!=sha(gray)
                or context['mask'].shape!=gray.shape or context['mask'].dtype!=bool
                or context['mask_sha256']!=sha(context['mask'].astype(np.uint8))):raise ValueError('Stale source head context')
        readonly=context['mask']
    blocked=(protected & ~readonly)|(roles==6)
    graph=defaultdict(set);physical=defaultdict(list);lookup={c['id']:c for c in geometry};total=0
    for c in geometry:
        p=np.asarray(c['support_points']);total+=len(p)
        if total>POLICY['maximum_points']:raise ValueError('Source circle point budget')
        if (p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or not np.equal(p,np.rint(p)).all()
                or (p<0).any() or (p[:,0]>=gray.shape[1]).any() or (p[:,1]>=gray.shape[0]).any()
                or c['source_index_interval'][1]-c['source_index_interval'][0]!=len(p)-1
                or (len(p)>1 and (np.max(np.abs(np.diff(p,axis=0)),axis=1)!=1).any())):
            raise ValueError('Observed adjacent integer source walk required')
        for i,(a,b) in enumerate(zip(p,p[1:]),c['source_index_interval'][0]):
            key=edge(a,b);physical[key].append((c['id'],i));u,v=key;graph[u].add(v);graph[v].add(u)
    coordinates=np.asarray(list(graph),float)
    owners={}
    for index,obj in enumerate(objects):
        for token,count in ledger([obj]).items():
            if count!=1 or token in owners:raise ValueError('Ambiguous existing source ledger')
            owners[token]=index
    withheld=set(ledger(result.get('withheld',[])))
    groups=defaultdict(list)
    for i,obj in enumerate(objects):
        if obj['kind']=='arc' and obj.get('circle_family_support') and not obj.get('semantic_ownership_confirmed'):
            groups[object_sha(obj['circle_family_support'])].append(i)
    if len(groups)>POLICY['maximum_families']:raise ValueError('Source circle family budget')
    consumed=set();replacements=[]
    audit=dict(policy=POLICY,route_work=0,groups=len(groups),accepted=[],rejections=[])
    _,ink=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU);support=cv2.dilate(ink,np.ones((3,3),np.uint8))
    for family,indices in groups.items():
        checkpoint('source_circle_family')
        if len(indices)<2:continue
        reason=None;paths=[];seed=objects[indices[0]];center=np.asarray(seed['center_px']);radius=seed['radius_px']
        intrinsic={objects[i]['role'] for i in indices}&(set(range(1,10))-{4})
        if len(intrinsic)>1:reason='conflicting_intrinsic_roles'
        for i in indices:
            obj=objects[i];p=np.asarray(obj['support_points'],int)
            angles=np.unwrap(np.arctan2(p[:,1]-center[1],p[:,0]-center[0]))
            if angles[-1]<angles[0]:p=p[::-1];angles=angles[::-1]
            if np.any(np.diff(angles)<-1e-9) or obj.get('semantic_ownership_confirmed'):
                reason='nonmonotonic_or_confirmed_seed';break
            paths.append((float(angles[0]%(2*math.pi)),p,i,float(angles[-1]-angles[0])))
        if reason:audit['rejections'].append(dict(family=family,reason=reason));continue
        paths.sort(key=lambda row:row[0]);route=[];turn=0.
        for (start,p,i,span),(next_start,q,j,_) in zip(paths,paths[1:]+paths[:1]):
            turn+=span+(next_start-(start+span))%(2*math.pi)
            bridge,error=unique_route(graph,coordinates,center,radius,tuple(p[-1]),tuple(q[0]),blocked,audit)
            if error:reason=error;break
            route.extend(p.tolist() if not route else p[1:].tolist());route.extend([list(x) for x in bridge[1:]])
        if not reason and not math.isclose(turn,2*math.pi,abs_tol=1e-6):reason='overlapping_sectors_or_multiple_turns'
        if not reason and (route[0]!=route[-1] or len(set(map(tuple,route[:-1])))!=len(route)-1):reason='non_simple_cycle'
        if reason:audit['rejections'].append(dict(family=family,reason=reason));continue
        p=np.asarray(route,int)
        if blocked[p[:,1],p[:,0]].any():audit['rejections'].append(dict(family=family,reason='protected_cycle'));continue
        cycle_edges={edge(a,b) for a,b in zip(p,p[1:])};tokens=set();readonly_edges=[]
        old_links={edge(*link['points_px']) for i in indices for link in objects[i].get('source_junction_links',[])}
        for key in cycle_edges:
            observations=physical.get(key,[])
            if len(observations)!=1:
                if not observations and key in old_links:continue
                reason='ambiguous_or_unobserved_source_edge';break
            token=observations[0]
            if token in withheld:
                if not any(readonly[y,x] for x,y in key):reason='protected_source_owner';break
                readonly_edges.append(key);continue
            index=owners.get(token)
            if index is None or token in consumed:reason='absent_or_consumed_owner';break
            obj=objects[index]
            if index not in indices and (obj['kind']!='polyline' or obj.get('semantic_ownership_confirmed') or obj['role'] not in (4,255)):
                reason='typed_or_confirmed_connector';break
            tokens.add(token)
        seed_tokens=set(ledger([objects[i] for i in indices]))
        if not reason and not seed_tokens<=tokens:reason='seed_membership_not_on_cycle'
        if reason:audit['rejections'].append(dict(family=family,reason=reason));continue
        solution=circle_solution(p,True,max(gray.shape)*4)
        if solution is None or solution[2]>FIT['sensitivity_px']:
            audit['rejections'].append(dict(family=family,reason='unstable_closed_fit'));continue
        c,r,sensitivity=solution;errors=np.abs(np.linalg.norm(p-c,axis=1)-r)
        if errors.max()>FIT['max_px'] or np.percentile(errors,95)>FIT['p95_px']:
            audit['rejections'].append(dict(family=family,reason='source_fit_error'));continue
        model=checked(dict(kind='circle',center_px=c.tolist(),radius_px=float(r),
            fit_max_px=float(errors.max()),fit_p95_px=float(np.percentile(errors,95)),
            parameter_sensitivity_native_px=float(sensitivity),parameter_evidence='unique_closed_observed_source_family'),p,support)
        if model is None:audit['rejections'].append(dict(family=family,reason='reverse_or_ink_fit'));continue
        members=members_for(tokens,lookup)
        links=[link for i in indices for link in objects[i].get('source_junction_links',[])]+[
            dict(points_px=[list(a),list(b)],evidence='read_only_automatic_head_source_edge',
                head_context_source_sha256=sha(gray)) for a,b in readonly_edges]
        certificate=dict(seed_object_ids=[objects[i]['id'] for i in indices],observed_closed_cycle=True,
            all_gap_routes_unique=True,added_source_edges=0,read_only_head_edges=len(readonly_edges),
            protected_ink_erased=False,source_points=len(p),head_ids=[] if context is None else context['head_ids'])
        replacement=dict(**model,id='source-family-circle/'+object_sha(dict(members=members,model=model))[:24],
            source_members=members,path_ids=list(dict.fromkeys(m['path_id'] for m in members)),support_points=p.tolist(),
            source_junction_links=links,source_cycle_certificate=certificate,role=255,status='draft_requires_review',
            semantic_ownership_confirmed=False,physical_geometry_approved=False)
        replacements.append(replacement);consumed|=tokens
        audit['accepted'].append(dict(id=replacement['id'],**certificate))
    output=[]
    for index,obj in enumerate(objects):
        own=set(ledger([obj]));taken=own&consumed
        if not taken:output.append(obj);continue
        if own<=consumed:continue
        if obj['kind']!='polyline':raise ValueError('Source circle partially consumed a typed object')
        for member in members_for(own-consumed,lookup):
            c=lookup[member['candidate_id']];lo,hi=member['source_index_interval'];start=c['source_index_interval'][0]
            points=c['support_points'][lo-start:hi-start+1]
            output.append(dict(kind='polyline',points_px=compact(np.asarray(points)),closed=False,
                support_points=points,source_members=[member],path_ids=[member['path_id']],role=obj['role'],
                id='source-circle-remainder/'+object_sha(member)[:24],status='draft_requires_review',
                semantic_ownership_confirmed=False,fit_max_px=0.,fit_p95_px=0.))
    output+=replacements
    if ledger(objects+result.get('withheld',[]))!=ledger(output+result.get('withheld',[])) or object_sha(assembly)!=before:
        raise ValueError('Source circle changed ownership ledger or baseline')
    result.update(objects=output,object_count=len(output),kind_counts=dict(Counter(o['kind'] for o in output)),
        source_family_cycles=audit)
    return result
