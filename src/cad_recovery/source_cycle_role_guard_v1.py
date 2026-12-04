"""Preserve a source-certified CIRCLE across partial automatic arrow labels.

This makes no contour-layer claim. All other semantic decisions remain in the
existing guard, including actual conflicting or reviewed ownership.
"""
from collections import Counter,defaultdict
from copy import deepcopy
from .arc_identity_role_guard_v1 import apply as previous
from .primitive_role_guard_v1 import edge_inventory,point_inventory,source_points
from .geometry_preserving_role_export_v1 import verify_partition


def apply(assembly,gray,geometry,roles):
    result=previous(assembly,gray,geometry,roles)
    parents={o['id']:o for o in assembly['objects']};children=defaultdict(list)
    lookup={c['id']:c for c in geometry}
    for obj in result['objects']:
        children[obj['semantic_role_guard'].get('parent_object_id',obj['id'])].append(obj)
    restored={}
    for identity,pieces in children.items():
        parent=parents[identity];certificate=parent.get('source_cycle_certificate',{})
        if (parent['kind']!='circle' or parent.get('semantic_ownership_confirmed')
                or not certificate.get('observed_closed_cycle') or not certificate.get('all_gap_routes_unique')
                or certificate.get('added_source_edges')!=0 or certificate.get('protected_ink_erased') is not False
                or any(p.get('semantic_ownership_confirmed') for p in pieces)):
            continue
        points=source_points(parent,lookup);counts=Counter(map(int,roles[points[:,1],points[:,0]]))
        if not (set(counts)&set(range(1,10)))<={4} or not counts.get(255):continue
        verify_partition(dict(objects=[parent]),dict(objects=pieces))
        obj=deepcopy(parent);obj['role']=255
        obj['semantic_role_guard']=dict(decision='whole_source_cycle_automatic_head_role_unknown',
            previous_role=parent['role'],assigned_role=255,observed_role_counts={str(k):v for k,v in sorted(counts.items())},
            source_points=len(points),whole_model_unchanged=True,source_cycle_certificate=certificate,
            rejected_role_only_splits=len(pieces),semantic_ownership_confirmed=False)
        restored[identity]=obj
    output=[];seen=set()
    for obj in result['objects']:
        identity=obj['semantic_role_guard'].get('parent_object_id',obj['id'])
        if identity not in restored:output.append(obj)
        elif identity not in seen:output.append(restored[identity]);seen.add(identity)
    if (edge_inventory(output)!=edge_inventory(assembly['objects'])
            or point_inventory(output)!=point_inventory(assembly['objects'])):
        raise ValueError('Whole source circle changed membership')
    verify_partition(assembly,dict(objects=output))
    result.update(objects=output,object_count=len(output),kind_counts=dict(Counter(o['kind'] for o in output)),
        multi_candidate_objects=sum(len({m['candidate_id'] for m in o['source_members']})>1 for o in output),
        source_cycle_role_guard=dict(version='source-cycle-role-guard/1.0',kept_whole=list(restored),
            semantic_role_claimed=False,source_membership_exact=True))
    result['primitive_role_guard'].update(output_objects=len(output),
        decisions=dict(Counter(o['semantic_role_guard']['decision'] for o in output)),
        changed_role_objects=sum(o['role']!=o['semantic_role_guard']['previous_role'] for o in output))
    return result
