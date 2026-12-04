"""Isolated source-graph continuation candidate; no fit or service admission.

A work quantum limits traversal operations, never whole-page path count.
Checkpoints include active paths, source/frame identity and an integrity digest.
Existing adjacency rules and image/skeleton resource bounds are retained.
"""
import copy
import hashlib
import json

import numpy as np

VERSION = 'resumable-source-paths/1.0'
OFFSETS = ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


class Cancelled(RuntimeError):
    """The cursor remains usable/checkpointable after cooperative cancellation."""


class Cursor:
    def __init__(self, skeleton, *, context):
        if (skeleton.dtype != np.uint8 or skeleton.ndim != 2
                or not 0 < skeleton.size <= 4194304):
            raise ValueError('Bounded uint8 skeleton required')
        if not isinstance(context, dict) or not context.get('source_sha256'):
            raise ValueError('Source/frame context required')
        yy, xx = np.nonzero(skeleton)
        if len(xx) > 120000:
            raise ValueError('skeleton_pixel_budget')
        self.pixels = np.c_[xx, yy]
        index = {(int(x),int(y)): i for i,(x,y) in enumerate(self.pixels)}
        self.neighbors = []
        for x,y in self.pixels:
            adjacent = []
            for dx,dy in OFFSETS:
                j = index.get((int(x+dx),int(y+dy)))
                if j is None:
                    continue
                if dx and dy and ((int(x+dx),int(y)) in index or (int(x),int(y+dy)) in index):
                    continue
                adjacent.append(j)
            self.neighbors.append(adjacent)
        self.critical = [i for i,n in enumerate(self.neighbors) if len(n) != 2]
        self.critical_set = set(self.critical)
        self.edges = {self.edge(i,j) for i,n in enumerate(self.neighbors) for j in n}
        self.binding = dict(version=VERSION, context=copy.deepcopy(context),
            shape=list(skeleton.shape), skeleton_sha256=hashlib.sha256(skeleton.tobytes()).hexdigest(),
            graph_sha256=digest(self.neighbors))
        # Fail before consuming work if context cannot be serialized faithfully.
        digest(self.binding)
        self.state = dict(phase=0, vertex=0, neighbor=0, active=[], paths=[],
                          isolated=[], operations=0)
        self.used = set()

    @staticmethod
    def edge(a,b):
        return (min(a,b),max(a,b))

    @property
    def complete(self):
        return self.state['phase'] == 3

    def _finish_path(self):
        self.state['paths'].append(self.state['active'])
        self.state['active'] = []

    def advance(self, operations=4096, *, cancelled=None):
        if type(operations) is not int or operations < 1:
            raise ValueError('Positive operation quantum required')
        for _ in range(operations):
            if cancelled is not None and cancelled():
                raise Cancelled('Source traversal cancelled; checkpoint available')
            if self.complete:
                break
            s = self.state
            s['operations'] += 1
            if s['active']:
                chain = s['active']
                if chain[-1] in self.critical_set or chain[-1] == chain[0]:
                    self._finish_path()
                    continue
                options = [j for j in self.neighbors[chain[-1]] if j != chain[-2]]
                if not options or self.edge(chain[-1],options[0]) in self.used:
                    self._finish_path()
                    continue
                nxt = options[0]
                self.used.add(self.edge(chain[-1],nxt))
                chain.append(nxt)
                continue
            population = self.critical if s['phase'] == 0 else range(len(self.pixels))
            if s['vertex'] >= len(population):
                s.update(phase=s['phase']+1, vertex=0, neighbor=0)
                continue
            i = population[s['vertex']]
            if s['phase'] == 2:
                if not self.neighbors[i]:
                    s['isolated'].append(i)
                s['vertex'] += 1
                continue
            if s['neighbor'] >= len(self.neighbors[i]):
                s['vertex'] += 1
                s['neighbor'] = 0
                continue
            j = self.neighbors[i][s['neighbor']]
            s['neighbor'] += 1
            edge = self.edge(i,j)
            if edge not in self.used:
                self.used.add(edge)
                s['active'] = [i,j]
        if self.complete and (self.used != self.edges
                or self.state['isolated'] != [i for i,n in enumerate(self.neighbors) if not n]):
            raise ValueError('Incomplete edge/isolated coverage')
        return self.stats()

    def stats(self):
        return dict(version=VERSION, pixels=len(self.pixels), pixel_edges=len(self.edges),
            traced_edges=len(self.used), paths=len(self.state['paths']),
            isolated_pixels=len(self.state['isolated']), active_points=len(self.state['active']),
            operations=self.state['operations'], search_incomplete=not self.complete,
            white_gap_edges_added=0, downstream_CAD_ready=False)

    def checkpoint(self):
        payload = dict(binding=copy.deepcopy(self.binding), state=copy.deepcopy(self.state))
        return dict(payload=payload, sha256=digest(payload))

    @classmethod
    def restore(cls, skeleton, *, context, checkpoint):
        candidate = cls(skeleton, context=context)
        if not isinstance(checkpoint,dict) or set(checkpoint) != {'payload','sha256'}:
            raise ValueError('Invalid checkpoint envelope')
        payload = checkpoint['payload']
        if digest(payload) != checkpoint['sha256'] or payload.get('binding') != candidate.binding:
            raise ValueError('Foreign or corrupt checkpoint')
        # Reconstruct the deterministic state from its bounded operation count.
        # This validates cursors/paths as well as the checksum. Traversal replay
        # does not repeat fitting, OCR or any publication. Optimize only with a
        # separately checked state certificate if checkpoint cost warrants it.
        state = payload.get('state',{})
        operations = state.get('operations')
        upper = 8*len(candidate.edges)+8*len(candidate.pixels)+10
        if type(operations) is not int or not 0 <= operations <= upper:
            raise ValueError('Invalid checkpoint operation count')
        if operations:
            candidate.advance(operations)
        if candidate.state != state:
            raise ValueError('Inconsistent traversal checkpoint')
        return candidate

    def paths(self):
        if not self.complete:
            raise ValueError('Incomplete source paths')
        rows = []
        for ordinal,chain in enumerate(self.state['paths']):
            rows.append(dict(points=self.pixels[chain].astype(float),
                closed=chain[0] == chain[-1], start_degree=len(self.neighbors[chain[0]]),
                end_degree=len(self.neighbors[chain[-1]]), source_id=f'source-{ordinal:05d}',
                path_id=f'observed-path-{ordinal:05d}'))
        for ordinal,i in enumerate(self.state['isolated']):
            rows.append(dict(points=self.pixels[[i]].astype(float), closed=False,
                start_degree=0,end_degree=0,source_id=f'isolated-{ordinal:05d}',
                path_id=f'isolated-{ordinal:05d}'))
        return rows
