"""Read an unresolved automatic axis owner without transferring its source edges.

The existing cycle search and numerical fitter are reused unchanged. A search
projection admits possible evidence; the final objects retain original owners.
"""
from collections import Counter
from copy import deepcopy

import numpy as np

from . import source_family_cycle_v1 as previous
from .closed_primitive_cycle_v1 import ledger
from .grid_role_revision_v1 import sha
from .part_admission_v1 import object_sha

POLICY = dict(version='shared-role-cycle/1.0', read_only_roles=[5],
              only_unresolved_polylines=True, entire_owner_required=True,
              source_roles_changed=False, ownership_transferred=False,
              numerical_cycle_search_changed=False)


def eligible(obj, roles, protected):
    if (obj['kind'] != 'polyline' or obj['role'] != 5
            or obj.get('reason') != 'unsupported_or_unstable_primitive'
            or obj.get('semantic_ownership_confirmed') or obj.get('reviewer')
            or any(key in obj for key in ('axis_pattern_evidence', 'axis_review', 'axis_component_contract'))):
        return False
    points = np.asarray(obj['support_points'], int)
    if len(points) < 2 or protected[points[:, 1], points[:, 0]].any():
        return False
    observed = set(map(int, roles[points[:, 1], points[:, 0]]))
    return 5 in observed and observed <= {5, 255}


def apply(assembly, gray, geometry, *, roles, protected, context=None):
    if (gray.dtype != np.uint8 or gray.ndim != 2 or not 0 < gray.size <= 4000000
            or roles.shape != gray.shape or roles.dtype != np.uint8
            or protected.shape != gray.shape or protected.dtype != bool):
        raise ValueError('Aligned bounded shared-role source required')
    original_sha = object_sha(assembly)
    projected = deepcopy(assembly)
    candidates = {obj['id']: obj for obj in assembly['objects'] if eligible(obj, roles, protected)}
    for obj in projected['objects']:
        if obj['id'] in candidates:
            obj['role'] = 255  # Search admission only; never the emitted axis owner.
    result = previous.apply(projected, gray, geometry, roles=roles, protected=protected, context=context)
    lookup = {c['id']: c for c in geometry}
    proofs = []
    restore = set()
    for circle in result['objects']:
        if not circle.get('source_cycle_certificate') or circle['id'] in {o['id'] for o in assembly['objects']}:
            continue
        tokens = set(ledger([circle]))
        shared = [obj for obj in candidates.values() if tokens & set(ledger([obj]))]
        if not shared:
            continue
        if any(not set(ledger([obj])) <= tokens for obj in shared):
            # One bounded fallback; no repeated search with successively weaker rules.
            result = previous.apply(assembly, gray, geometry, roles=roles, protected=protected, context=context)
            result['shared_role_cycles'] = dict(policy=POLICY, accepted=[],
                rejected=['read_only_owner_not_whole'], original_roles_unchanged=True)
            return result
        shared_tokens = set(ledger(shared))
        circle['source_members'] = previous.members_for(tokens-shared_tokens, lookup)
        circle['path_ids'] = list(dict.fromkeys(m['path_id'] for m in circle['source_members']))
        bindings = []
        links = circle['source_junction_links']
        for owner in shared:
            restore.add(owner['id'])
            bindings.append(dict(object_id=owner['id'], original_object_sha256=object_sha(owner),
                role=owner['role'], source_members=deepcopy(owner['source_members']),
                support_points=deepcopy(owner['support_points'])))
            for candidate_id, index in sorted(ledger([owner])):
                source = lookup[candidate_id]
                offset = index-source['source_index_interval'][0]
                links.append(dict(points_px=source['support_points'][offset:offset+2],
                    evidence='read_only_unresolved_automatic_role_source_edge', role=5,
                    source_owner_id=owner['id'], candidate_id=candidate_id, source_edge_index=index,
                    source_sha256=sha(gray)))
        certificate = circle['source_cycle_certificate']
        certificate.update(shared_role_policy=POLICY, source_sha256=sha(gray), role_map_sha256=sha(roles),
            read_only_role_owners=bindings, read_only_role_edges=len(shared_tokens),
            read_only_owner_bindings_sha256=object_sha(bindings))
        circle['id'] = 'shared-role-circle/'+object_sha(dict(members=circle['source_members'],
            center=circle['center_px'], radius=circle['radius_px'], certificate=certificate))[:24]
        proofs.append(dict(id=circle['id'], owners=[obj['id'] for obj in shared],
            read_only_edges=len(shared_tokens), source_ownership_transferred=False))
    # Non-consumed projected owners must also recover their original metadata.
    output = []
    present = set()
    for obj in result['objects']:
        identity = obj['id']
        output.append(deepcopy(candidates[identity]) if identity in candidates else obj)
        present.add(identity)
    output.extend(deepcopy(candidates[identity]) for identity in sorted(restore-present))
    if (ledger(assembly['objects']+assembly.get('withheld', []))
            != ledger(output+result.get('withheld', [])) or object_sha(assembly) != original_sha):
        raise ValueError('Shared role cycle changed original ownership or input')
    result.update(objects=output, object_count=len(output), kind_counts=dict(Counter(o['kind'] for o in output)),
        shared_role_cycles=dict(policy=POLICY, accepted=proofs, rejected=[], original_roles_unchanged=True))
    # Rebuild audit identities after the ownership-preserving projection.
    result['source_family_cycles']['accepted'] = [dict(id=o['id'], **o['source_cycle_certificate'])
        for o in output if o.get('source_cycle_certificate') and o['id'] not in {x['id'] for x in assembly['objects']}]
    return result
