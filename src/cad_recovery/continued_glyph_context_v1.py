"""Complete eligible glyph facts with unchanged source/row/topology predicates.

256 is no longer a page output cap. The existing 4096-component domain and
2M cumulative glyph ROI budget remain; partial evaluation remains incomplete.
"""
import numpy as np
import cv2
from skimage.morphology import skeletonize
from . import continued_grid_role_revision_v1 as grids
from .continued_grid_role_revision_v1 import POLICY,POPCOUNT,adjacency_bits
from .continued_interval_support_v1 import checkpoint,record


def _domain(stats):
    if len(stats)>4097:
        raise ValueError('Glyph context component domain exceeds 4096')


def component_rows(facts):
    options = []
    for swap in (False, True):
        eligible = []
        for f in facts:
            box = f['box'] if not swap else [f['box'][1], f['box'][0], f['box'][3], f['box'][2]]
            width, height = box[2]-box[0], box[3]-box[1]
            # A thick rule must not set the minimum size of nearby thin text.
            if max(5., 1.5*f['stroke']) <= height <= min(120., 24*f['stroke']) and .15 <= width/height <= 2.2:
                eligible.append({**f, 'box': box, 'height': height})
        candidates = {}
        for seed in eligible:
            checkpoint('glyph_row_seed')
            peers = [g for g in eligible if .6 <= g['height']/seed['height'] <= 1.6
                     and abs(g['box'][3]-seed['box'][3]) <= .5*seed['height']]
            peers.sort(key=lambda g: g['box'][0])
            groups = []
            for g in peers:
                if groups and g['box'][0]-groups[-1][-1]['box'][2] <= 2*max(g['height'], groups[-1][-1]['height']):
                    groups[-1].append(g)
                else:
                    groups.append([g])
            for group in groups:
                if len(group) >= 3:
                    candidates[tuple(sorted(g['id'] for g in group))] = group
        rows, seen = [], set()
        for group in sorted(candidates.values(), key=lambda gs: (np.median([g['box'][3] for g in gs]), tuple(g['id'] for g in gs))):
            baseline = float(np.median([g['box'][3] for g in group]))
            height = float(np.median([g['height'] for g in group]))
            if seen & {g['id'] for g in group} or any(abs(baseline-r['baseline']) < .8*height for r in rows):
                continue
            rows.append({'component_ids': [g['id'] for g in group], 'baseline': baseline, 'height': height})
            seen.update(g['id'] for g in group)
        widths = [g['stroke'] for g in eligible if g['id'] in seen]
        options.append({'rows': rows, 'glyph_count': len(seen), 'glyph_component_ids': sorted(seen),
                        'glyph_stroke_px': float(np.median(widths)) if widths else None, 'swapped_axes': swap})
    best = max(options, key=lambda p: (len(p['rows']), p['glyph_count']))
    best['supported'] = len(best['rows']) >= 2 and best['glyph_count'] >= 6
    best['height_normalization'] = 'each_component_observed_stroke_not_grid_rule_width'
    return best


def source_glyph_context(grid, ink, labels, stats, distance, items, audit):
    _domain(stats)
    attached = set()
    for identity in grid['interval_ids']:
        points = np.rint(items[identity]['points_px']).astype(int)
        attached.update(labels[points[:, 1], points[:, 0]].tolist())
    u, n = np.asarray(grid['u']), np.asarray(grid['n'])
    left, top, right, bottom = grid['local_box']
    facts = []
    for number in range(1, len(stats)):
        checkpoint('source_glyph_component')
        if number in attached:
            continue
        x, y, w, h, area = map(int, stats[number])
        if x <= 0 or y <= 0 or x+w >= ink.shape[1] or y+h >= ink.shape[0] or max(w, h) > 192 or area < 6:
            continue
        center = np.array([x+w/2, y+h/2])
        if not (left < center @ u < right and top < center @ n < bottom):
            continue
        audit['glyph_roi_pixels'] += w*h
        if audit['glyph_roi_pixels'] > 2000000:
            audit['limits'].append('glyph_roi_budget')
            break
        local = labels[y:y+h, x:x+w] == number
        skeleton = skeletonize(local, method='zhang').astype(np.uint8)*255
        degree = grids.POPCOUNT[grids.adjacency_bits(skeleton)]
        ends = int(np.count_nonzero((skeleton > 0) & (degree == 1)))
        branches = int(np.count_nonzero((skeleton > 0) & (degree >= 3)))
        holes = cv2.connectedComponents(np.pad((~local).astype(np.uint8), 1, constant_values=1), connectivity=4)[0]-2
        if ends < 1 or not (branches or holes):
            continue
        yy, xx = np.nonzero(local)
        points = np.column_stack((xx+x, yy+y))
        a, b = points @ u, points @ n
        sy, sx = np.nonzero(skeleton)
        stroke = float(np.quantile(2*distance[y+sy, x+sx]-1, .25))
        facts.append({'id': number, 'box': [float(a.min()), float(b.min()), float(a.max()+1), float(b.max()+1)],
                      'stroke': max(1., stroke), 'endpoints': ends, 'branches': branches, 'holes': int(holes)})

    record('glyph_context',producer='source_region',facts=len(facts),components=len(stats)-1,roi_pixels=audit['glyph_roi_pixels'])
    return component_rows(facts)


def grid_glyph_context(grid,ink,labels,stats,distance,items,audit):
    _domain(stats)
    grid_labels=set();widths=[]
    for identity in grid['interval_ids']:
        p=np.rint(items[identity]['points_px']).astype(int)
        inside=(p>=0).all(1)&(p[:,0]<ink.shape[1])&(p[:,1]<ink.shape[0]);p=p[inside]
        if len(p):
            grid_labels.update(labels[p[:,1],p[:,0]].tolist());r=distance[p[:,1],p[:,0]];widths.extend((2*r[r>0]-1).tolist())
    pen=float(np.median(widths)) if widths else 1.;u=np.asarray(grid['u']);n=np.asarray(grid['n']);box=grid['local_box'];facts=[]
    for identity in range(1,len(stats)):
        checkpoint('grid_glyph_component')
        if identity in grid_labels:continue
        x,y,w,h,area=map(int,stats[identity])
        if x<=0 or y<=0 or x+w>=ink.shape[1] or y+h>=ink.shape[0] or max(w,h)>192 or area<6:continue
        center=np.array([x+w/2,y+h/2]);s,t=center@u,center@n
        if not (box[0]<s<box[2] and box[1]<t<box[3]):continue
        audit['glyph_roi_pixels']+=w*h
        if audit['glyph_roi_pixels']>POLICY['maximum_glyph_roi_pixels']:audit['limits'].append('glyph_roi_budget');break
        local=labels[y:y+h,x:x+w]==identity;skeleton=skeletonize(local,method='zhang').astype(np.uint8)*255
        degree=POPCOUNT[adjacency_bits(skeleton)];ends=int(np.count_nonzero((skeleton>0)&(degree==1)))
        branches=int(np.count_nonzero((skeleton>0)&(degree>=3)))
        holes=cv2.connectedComponents(np.pad((~local).astype(np.uint8),1,constant_values=1),connectivity=4)[0]-2
        if ends<1 or not (branches or holes):continue
        yy,xx=np.nonzero(local);points=np.column_stack((xx+x,yy+y));a=points@u;b=points@n
        sy,sx=np.nonzero(skeleton);measured=2*distance[y+sy,x+sx]-1
        facts.append({'id':identity,'box':[float(a.min()),float(b.min()),float(a.max()+1),float(b.max()+1)],
            'stroke':float(np.quantile(measured,.25)),'stroke_median':float(np.median(measured)),
            'endpoints':ends,'branches':branches,'holes':int(holes)})

    options=[]
    for swap in (False,True):
        glyphs=[]
        for f in facts:
            b=f['box'] if not swap else [f['box'][1],f['box'][0],f['box'][3],f['box'][2]];width,height=b[2]-b[0],b[3]-b[1]
            if max(5.,1.5*pen)<=height<=min(120.,20*pen) and .15<=width/height<=2.2:glyphs.append({**f,'box':b,'height':height})
        candidates={}
        for seed in glyphs:
            checkpoint('grid_glyph_row_seed')
            peers=[g for g in glyphs if .6<=g['height']/seed['height']<=1.6 and abs(g['box'][3]-seed['box'][3])<=.5*seed['height']]
            peers.sort(key=lambda g:g['box'][0]);groups=[]
            for g in peers:
                if groups and g['box'][0]-groups[-1][-1]['box'][2]<=2*max(g['height'],groups[-1][-1]['height']):groups[-1].append(g)
                else:groups.append([g])
            for group in groups:
                if len(group)>=3:candidates[tuple(sorted(g['id'] for g in group))]=group
        rows=[];seen=set()
        for group in sorted(candidates.values(),key=lambda p:(np.median([g['box'][3] for g in p]),tuple(g['id'] for g in p))):
            baseline=float(np.median([g['box'][3] for g in group]));height=float(np.median([g['height'] for g in group]))
            if seen&{g['id'] for g in group} or any(abs(baseline-r['baseline'])<.8*height for r in rows):continue
            rows.append({'component_ids':[g['id'] for g in group],'baseline':baseline,'height':height});seen.update(g['id'] for g in group)
        selected=[g for g in glyphs if g['id'] in seen];stroke=float(np.median([g['stroke'] for g in selected])) if selected else None
        options.append({'rows':rows,'glyph_count':len(seen),'glyph_component_ids':sorted(seen),
            'glyph_stroke_px':stroke,'glyph_width_estimator':'median_of_component_DT_q25_2r_minus_1','swapped_axes':swap})
    best=max(options,key=lambda p:(len(p['rows']),p['glyph_count']));best['grid_stroke_px']=pen
    best['supported']=len(best['rows'])>=2 and best['glyph_count']>=6 and best['glyph_stroke_px'] is not None
    record('glyph_context',producer='grid_revision',facts=len(facts),components=len(stats)-1,roi_pixels=audit['glyph_roi_pixels'])
    return best
