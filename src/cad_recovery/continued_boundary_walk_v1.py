"""Whole-face continuation; same analytic areas and geometric validity tests.

Explicit fork, original modules retained. Graph/raster resource limits and the
512 boundary receiver remain;256 pieces is a checkpoint quantum, not an end.
"""
import math
import numpy as np
from .continued_interval_support_v1 import segments,split_intersections,checkpoint
from .primitive_graph_qa_v1 import assemble,adjacency,Incomplete
from .cad_validation_geometry_v1 import arc_data,finite

def loop_data(parts, tolerance, *, closed=True):
    if not parts: raise ValueError('Empty contour')
    gaps = [math.dist(parts[i][1], parts[i+1][0]) for i in range(len(parts)-1)]
    if closed: gaps.append(math.dist(parts[-1][1], parts[0][0]))
    if max(gaps, default=0.) > tolerance: raise ValueError('Contour has an endpoint gap')
    area, flat, chord_error = 0., [], 0.
    for a, b, bulge in parts:
        if math.dist(a, b) <= tolerance: raise ValueError('Zero-length contour segment')
        area += (a[0]*b[1]-b[0]*a[1])/2
        if bulge:
            center, radius, start, sweep = arc_data(a, b, bulge)
            area += radius*radius*(sweep-math.sin(sweep))/2
            desired = max(1, math.ceil(abs(sweep)/max(1e-5, 2*math.acos(max(-1., 1-min(.001, radius)/radius)))))
            count = min(128, desired)
            chord_error = max(chord_error, radius*(1-math.cos(abs(sweep)/(2*count))))
            flat.extend([(center[0]+radius*math.cos(start+sweep*i/count),
                          center[1]+radius*math.sin(start+sweep*i/count)) for i in range(count)])
        else: flat.append(a)
        if len(flat) > 120000: raise ValueError('whole_boundary_vertex_budget')
        checkpoint('boundary_flattening')
    if not closed: flat.append(parts[-1][1])
    if not all(finite(v) for p in flat for v in p) or not finite(area) or not finite(chord_error):
        raise ValueError('Derived topology is outside finite range')
    if closed and abs(area) <= tolerance*tolerance: raise ValueError('Zero-area closed contour')
    return {'signed_area': area, 'max_gap': max(gaps, default=0.), 'chord_error_bound': chord_error,
            'flat': flat, 'closed': closed}


def boundaries(geometry,shape,stroke):
    try:
        parts,isolated,_=segments(geometry);checks,_=split_intersections(parts)
        nodes,edges,_,_=assemble(parts,isolated);adj=adjacency(nodes,edges)
        def tangent(half):
            index,sign=half;e=edges[index];s=e['segment'];t=e['low'] if sign==1 else e['high']
            if s['kind']=='line':d=sign*(s['b']-s['a'])
            else:
                a=s['start']+s['sweep']*t;d=sign*np.array([-math.sin(a),math.cos(a)])
            return math.atan2(d[1],d[0])
        ordered=[sorted(a,key=tangent) for a in adj];positions=[{h:i for i,h in enumerate(a)} for a in ordered]
        seen=set();loops=[];rejected=[];fingerprints=set()
        from .primitive_graph_qa_v1 import point
        for index in range(len(edges)):
            for sign in (1,-1):
                first=(index,sign)
                if first in seen:continue
                current=first;walk=[]
                while current not in seen:
                    seen.add(current);walk.append(current);j,d=current;e=edges[j]
                    end=e['b'] if d==1 else e['a'];order=ordered[end]
                    current=order[(positions[end][(j,-d)]-1)%len(order)]
                if current!=first:raise Incomplete('inconsistent_boundary_walk')
                reduced=[]
                for h in walk:
                    if reduced and reduced[-1]==(h[0],-h[1]):reduced.pop()
                    else:reduced.append(h)
                while len(reduced)>1 and reduced[0]==(reduced[-1][0],-reduced[-1][1]):reduced=reduced[1:-1]
                if not reduced:continue
                checkpoint('whole_boundary_walk')
                pieces=[];owners=set();vertices=[]
                for piece_index,(j,d) in enumerate(reduced):
                    if piece_index % 256 == 0:checkpoint('boundary_piece_portion')
                    e=edges[j];s=e['segment'];lo,hi=(e['low'],e['high']) if d==1 else (e['high'],e['low'])
                    a,b=point(s,lo),point(s,hi)
                    bulge=math.tan(s['sweep']*(hi-lo)/4) if s['kind']=='arc' else 0.
                    pieces.append((tuple(a),tuple(b),bulge));owners.update(e['owners']);vertices.append(e['a'] if d==1 else e['b'])
                if len(set(vertices))!=len(vertices):rejected.append('non_simple_boundary_walk');continue
                try:data=loop_data(pieces,1e-7)
                except ValueError as error:rejected.append(str(error));continue
                area=abs(data['signed_area'])
                if area<64*stroke*stroke:continue
                flat=np.asarray(data['flat'],float);lo=flat.min(axis=0);hi=flat.max(axis=0)
                if min(hi-lo)<6*stroke:continue
                signature=(tuple(sorted(owners)),round(area,4))
                if signature in fingerprints:continue
                fingerprints.add(signature)
                near_edge=min(lo[0],lo[1],shape[1]-1-hi[0],shape[0]-1-hi[1])
                frame=bool((hi[0]-lo[0])>=.7*shape[1] and (hi[1]-lo[1])>=.7*shape[0] and near_edge<=3*stroke)
                loops.append({'id':f'boundary-{len(loops):04d}','owners':sorted(owners),'polygon':flat.tolist(),
                    'area_px2':area,'box':[*lo.tolist(),*hi.tolist()],'frame_hypothesis':frame,
                    'chord_error_px':data['chord_error_bound'],'orientation':'bounded_face' if data['signed_area']>0 else 'component_outline',
                    'semantic_ownership_confirmed':False})
                if len(loops)>=512:raise Incomplete('boundary_count_budget')
        return {'boundaries':loops,'rejected':rejected,'pair_checks':checks,'search_incomplete':False}
    except Incomplete as error:
        return {'boundaries':[],'rejected':[str(error)],'search_incomplete':True}
