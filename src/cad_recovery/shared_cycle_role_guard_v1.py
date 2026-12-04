"""Whole geometry may read uncertain axis evidence while retaining its owner."""
from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np

from .source_cycle_role_guard_v1 import apply as previous
from .primitive_role_guard_v1 import source_points, edge_inventory, point_inventory
from .geometry_preserving_role_export_v1 import verify_partition
from .grid_role_revision_v1 import sha
from .closed_primitive_cycle_v1 import ledger
from .part_admission_v1 import object_sha


def validated_shared_points(parent, assembly, gray, geometry, roles):
    certificate = parent.get('source_cycle_certificate', {})
    if (parent['kind'] != 'circle' or parent.get('semantic_ownership_confirmed')
            or certificate.get('shared_role_policy', {}).get('version') != 'shared-role-cycle/1.0'
            or certificate.get('source_sha256') != sha(gray) or certificate.get('role_map_sha256') != sha(roles)
            or not certificate.get('observed_closed_cycle') or not certificate.get('all_gap_routes_unique')
            or certificate.get('added_source_edges') != 0 or certificate.get('protected_ink_erased') is not False):
        return None
    owners = certificate.get('read_only_role_owners', [])
    if not owners or object_sha(owners) != certificate.get('read_only_owner_bindings_sha256'):
        return None
    owned = ledger([o for o in assembly['objects'] if o['id'] != parent['id']])
    own = ledger([parent]);lookup = {c['id']: c for c in geometry}
    points = set();seen = set()
    for owner in owners:
        if owner.get('role') != 5:
            return None
        tokens = ledger([owner])
        if not tokens or any(n != 1 or owned[token] != 1 or own[token] or token in seen for token,n in tokens.items()):
            return None
        seen.update(tokens)
        actual = set()
        for candidate_id,index in tokens:
            candidate = lookup.get(candidate_id)
            if candidate is None:
                return None
            start = index-candidate['source_index_interval'][0]
            if not 0 <= start < len(candidate['support_points'])-1:
                return None
            actual.update(map(tuple,candidate['support_points'][start:start+2]))
        if actual != set(map(tuple,owner['support_points'])):
            return None
        points.update(actual)
    if len(seen) != certificate.get('read_only_role_edges'):
        return None
    return points


def apply(assembly, gray, geometry, roles):
    result = previous(assembly, gray, geometry, roles)
    parents = {o['id']: o for o in assembly['objects']}
    children = defaultdict(list)
    for obj in result['objects']:
        children[obj['semantic_role_guard'].get('parent_object_id',obj['id'])].append(obj)
    lookup = {c['id']: c for c in geometry};restored = {}
    for identity,pieces in children.items():
        parent = parents[identity]
        shared = validated_shared_points(parent, assembly, gray, geometry, roles)
        if shared is None or any(o.get('semantic_ownership_confirmed') for o in pieces):
            continue
        points = source_points(parent,lookup)
        observed = roles[points[:,1],points[:,0]];counts = Counter(map(int,observed))
        axis_points = set(map(tuple,points[observed==5]))
        if not (set(counts)&set(range(1,10))) <= {4,5} or not counts.get(255) or not axis_points <= shared:
            continue
        verify_partition(dict(objects=[parent]),dict(objects=pieces))
        obj = deepcopy(parent);obj['role'] = 255
        obj['semantic_role_guard'] = dict(decision='whole_source_cycle_read_only_role_context_unknown',
            previous_role=parent['role'], assigned_role=255, source_points=len(points),
            observed_role_counts={str(k):v for k,v in sorted(counts.items())},
            source_cycle_certificate=parent['source_cycle_certificate'], whole_model_unchanged=True,
            retained_role_owner_edges=parent['source_cycle_certificate']['read_only_role_edges'],
            semantic_ownership_confirmed=False)
        restored[identity] = obj
    output = [];seen = set()
    for obj in result['objects']:
        identity = obj['semantic_role_guard'].get('parent_object_id',obj['id'])
        if identity not in restored:
            output.append(obj)
        elif identity not in seen:
            output.append(restored[identity]);seen.add(identity)
    if edge_inventory(output)!=edge_inventory(assembly['objects']) or point_inventory(output)!=point_inventory(assembly['objects']):
        raise ValueError('Shared circle role guard changed ownership')
    verify_partition(assembly,dict(objects=output))
    result.update(objects=output,object_count=len(output),kind_counts=dict(Counter(o['kind'] for o in output)),
        multi_candidate_objects=sum(len({m['candidate_id'] for m in o['source_members']})>1 for o in output),
        shared_cycle_role_guard=dict(version='shared-cycle-role-guard/1.0',kept_whole=list(restored),
            source_membership_exact=True,semantic_layer_claimed=False))
    result['primitive_role_guard'].update(output_objects=len(output),
        decisions=dict(Counter(o['semantic_role_guard']['decision'] for o in output)),
        changed_role_objects=sum(o['role']!=o['semantic_role_guard']['previous_role'] for o in output))
    return result
