"""Whole-domain interval support, exact predicates and global topology.

Only scheduling/capacity changes. No crops, semantic promotion or ink erasure.
Used inside a dedicated candidate child; resource supervision remains external.
"""
from collections import defaultdict
from contextvars import ContextVar
from contextlib import contextmanager
import math

import numpy as np
from . import interval_roles_v1 as old
from . import primitive_graph_qa_v1 as graph
from .resumable_source_paths_v1 import Cancelled

_cancel=ContextVar('interval_cancel',default=None)
_audit=ContextVar('interval_audit',default=None)


def checkpoint(stage):
    callback=_cancel.get()
    if callback is not None and callback():raise Cancelled('Cancelled during '+stage)


def record(stage,**values):
    audit=_audit.get()
    if audit is not None:audit.append(dict(stage=stage,**values))


@contextmanager
def context(*,cancelled=None):
    audit=[];one=_cancel.set(cancelled);two=_audit.set(audit)
    try:yield audit
    finally:_cancel.reset(one);_audit.reset(two)


def tracks(intervals,ink,scale):
    lines=[]
    for item in intervals:
        if not item['linear_context']:continue
        p=np.asarray(item['points_px'])[[0,-1]];length=np.linalg.norm(p[1]-p[0])
        lines.append(dict(points=p,u=(p[1]-p[0])/length,width=item['width_px'],interval_ids=[item['id']]))
    if not lines:
        record('tracks',linear=0,pairs=0,tracks=0);return [],False
    # A true join has endpoint distance <=3*min(widths). A cell of3*max(width)
    # guarantees every such endpoint is in the same or adjacent cell. Candidate
    # IDs sorted per i retain legacy union order; the exact predicates follow.
    cell=3*max(a['width'] for a in lines)
    bins=defaultdict(set)
    for i,a in enumerate(lines):
        for p in a['points']:bins[tuple(np.floor(p/cell).astype(int))].add(i)
    parents=list(range(len(lines)))
    def root(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    checks=0
    for i,a in enumerate(lines):
        checkpoint('tracks');near=set()
        for p in a['points']:
            x,y=np.floor(p/cell).astype(int)
            for dx in (-1,0,1):
                for dy in (-1,0,1):near.update(bins[(x+dx,y+dy)])
        for j in sorted(j for j in near if j>i):
            checks+=1;b=lines[j]
            if abs(a['u']@b['u'])<math.cos(math.radians(8)):continue
            normal=np.array([-a['u'][1],a['u'][0]]);width=min(a['width'],b['width'])
            if abs((b['points'].mean(axis=0)-a['points'][0])@normal)>max(1/scale,.6*width):continue
            gap,p,q=min([(np.linalg.norm(p-q),p,q) for p in a['points'] for q in b['points']],key=lambda v:v[0])
            if gap<=3*width and old.ink_segment(ink,p,q):parents[root(j)]=root(i)
    groups=defaultdict(list)
    for i,a in enumerate(lines):groups[root(i)].append(a)
    result=[]
    for group in groups.values():
        u=group[0]['u'];origin=group[0]['points'][0]
        points=np.concatenate([g['points'] for g in group]);projection=(points-origin)@u
        span=origin+np.array([projection.min(),projection.max()])[:,None]*u
        result.append(dict(id=f'track-{len(result):04d}',points=span,u=u,
            width=float(np.median([g['width'] for g in group])),length=float(np.ptp(projection)),
            interval_ids=sorted({v for g in group for v in g['interval_ids']})))
    record('tracks',linear=len(lines),pairs=checks,tracks=len(result),
           full_pairs=len(lines)*(len(lines)-1)//2,spatial_prefilter='conservative_endpoint_cells')
    return result,False


def segments(geometry):
    # The original4096 is now an object-conversion portion. Intersections and
    # face assembly still see the concatenated complete domain, never per-tile.
    parts=[];isolated=[];vertices=0
    if len({c['id'] for c in geometry})!=len(geometry):raise ValueError('Duplicate primitive IDs')
    for i in range(0,len(geometry),4096):
        checkpoint('boundary_segments')
        p,q,n=graph.segments(geometry[i:i+4096]);parts.extend(p);isolated.extend(q);vertices+=n
        if len(parts)>graph.POLICY['maximum_segments']:raise graph.Incomplete('segment_budget')
        if vertices>graph.POLICY['maximum_vertices']:raise graph.Incomplete('definition_vertex_budget')
    record('boundary_segments',objects=len(geometry),segments=len(parts),vertices=vertices)
    return parts,isolated,vertices


def split_intersections(parts):
    bins=defaultdict(list);checks=entries=0
    for i,s in enumerate(parts):
        checkpoint('boundary_intersections')
        lo=np.floor((np.asarray(s['box'][:2])-graph.EPS)/16).astype(int)
        hi=np.floor((np.asarray(s['box'][2:])+graph.EPS)/16).astype(int)
        entries+=int(np.prod(hi-lo+1))
        if entries>graph.POLICY['maximum_grid_entries']:raise graph.Incomplete('spatial_index_budget')
        nearby=set()
        for x in range(lo[0],hi[0]+1):
            for y in range(lo[1],hi[1]+1):nearby.update(bins[(x,y)])
        for j in sorted(nearby):
            other=parts[j];a=s['box'];b=other['box']
            if a[0]>b[2]+graph.EPS or b[0]>a[2]+graph.EPS or a[1]>b[3]+graph.EPS or b[1]>a[3]+graph.EPS:continue
            checks+=1
            if checks%250000==0:checkpoint('boundary_pair_portion')
            for p in graph.intersections(s,other):
                s['cuts'].append(graph.parameter(s,p));other['cuts'].append(graph.parameter(other,p))
        for x in range(lo[0],hi[0]+1):
            for y in range(lo[1],hi[1]+1):bins[(x,y)].append(i)
    record('boundary_intersections',pairs=checks,entries=entries)
    return checks,entries


def boundaries(geometry,shape,stroke):
    from .continued_boundary_walk_v1 import boundaries as walk
    value=walk(geometry,shape,stroke)
    if any('budget' in reason for reason in value['rejected']):value['search_incomplete']=True
    record('boundaries',count=len(value['boundaries']),incomplete=value['search_incomplete'],rejected=value['rejected'])
    return value
