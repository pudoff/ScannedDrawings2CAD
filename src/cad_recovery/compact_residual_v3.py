"""Exact rectangle-union -> connected HATCH regions, without a dense raster.

Coordinates are integer pixel-cell edges. Four-connected foreground and
disjoint-interior rectangular paths keep diagonal contacts separate and avoid
native CAD ambiguity for touching island holes.
This changes representation only; it never recognises engineering geometry.
"""
from collections import Counter, defaultdict
import argparse
from pathlib import Path
import hashlib
import json
import shutil

import ezdxf
from ezdxf.lldxf.tagwriter import TagCollector

APPID='CADRECOVERY_RESIDUAL'
ARCHIVE={'SOURCE_INK','ANNOTATION_SOURCE_REVIEW'}
MAX_VERTICES=1_000_000


def merge(intervals):
    result=[]
    for left,right in sorted(intervals):
        if result and left<=result[-1][1]:result[-1]=(result[-1][0],max(result[-1][1],right))
        else:result.append((left,right))
    return result


def bands(rectangles):
    events=defaultdict(list)
    for left,top,right,bottom in rectangles:
        if not(left<right and top<bottom):raise ValueError('Nonempty rectangle required')
        events[top].append(((left,right),1));events[bottom].append(((left,right),-1))
    levels=sorted(events);active=Counter();result=[]
    for y,next_y in zip(levels,levels[1:]):
        for interval,delta in events[y]:
            active[interval]+=delta
            if active[interval]==0:del active[interval]
        intervals=merge(active)
        if intervals:result.append((y,next_y,intervals))
    return result


def area(ring):return sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(ring,ring[1:]+ring[:1]))/2


def rings(rectangles):
    """One HATCH per 4-component, tiled by disjoint-interior rectangle paths.

    Shared edges are intentional; no self-pinched contour or touching island
    hole is passed to CAD island detection. Empty cells remain empty exactly.
    Only event bands are visited, never individual canvas pixels.
    """
    parents=[];tiles=[];previous=[];last_y=None
    def root(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    for top,bottom,intervals in bands(rectangles):
        if top!=last_y:previous=[]
        current=[]
        for left,right in intervals:
            index=len(parents);parents.append(index)
            tiles.append((left,top,right,bottom));current.append((left,right,index))
            for a,b,j in previous:
                if max(left,a)<min(right,b):parents[root(j)]=root(index)
        previous=current;last_y=bottom
    grouped=defaultdict(list)
    for i,(l,t,r,b) in enumerate(tiles):grouped[root(i)].append((l,t,r,b))
    result=[];vertices=0
    for rectangles in grouped.values():
        # Merge identical spans vertically; every rectangle has disjoint interior.
        merged=[];last={}
        for l,t,r,b in rectangles:
            key=(l,r)
            if key in last and merged[last[key]][3]==t:
                k=last[key];merged[k]=(l,merged[k][1],r,b)
            else:last[key]=len(merged);merged.append((l,t,r,b))
        loops=[[(l,t),(r,t),(r,b),(l,b)] for l,t,r,b in merged]
        vertices+=4*len(loops)
        if vertices>MAX_VERTICES:raise ValueError('Residual vertex budget exceeded')
        result.append(loops)
    return result


def scan_rings(loops):
    """Independent even-odd polygon scan conversion to canonical cell bands."""
    events=defaultdict(list)
    for ring in loops:
        for a,b in zip(ring,ring[1:]+ring[:1]):
            if a[0]==b[0] and a[1]!=b[1]:
                top,bottom=sorted((a[1],b[1]));events[top].append((a[0],1));events[bottom].append((a[0],-1))
    active=Counter();result=[];levels=sorted(events)
    for y,next_y in zip(levels,levels[1:]):
        for x,delta in events[y]:
            active[x]+=delta
            if active[x]==0:del active[x]
        crossings=sorted(x for x,n in active.items() for _ in range(n))
        if len(crossings)%2:raise ValueError('Odd polygon crossings')
        spans=merge([(a,b) for a,b in zip(crossings[::2],crossings[1::2]) if a<b])
        if spans:result.append((y,next_y,spans))
    return result


def canonical(rows):
    result=[]
    for t,b,spans in rows:
        if result and result[-1][1]==t and result[-1][2]==spans:result[-1]=(result[-1][0],b,spans)
        else:result.append((t,b,spans))
    return result


def pixel_box(entity,width,height):
    points={(round(v.x,6),round(v.y,6)) for v in entity.wcs_vertices()}
    if len(points)!=4:return None
    left=min(x for x,y in points);right=max(x for x,y in points);low=min(y for x,y in points);high=max(y for x,y in points)
    if points!={(x,y) for x in (left,right) for y in (low,high)}:return None
    raw=(left+.5,height-.5-high,right+.5,height-.5-low);box=tuple(round(v) for v in raw)
    if any(abs(a-b)>1e-6 for a,b in zip(raw,box)):return None
    l,t,r,b=box
    if not(0<=l<r<=width and 0<=t<b<=height):return None
    return box


def snapshot(entity):return [(tag.code,str(tag.value)) for tag in TagCollector.dxftags(entity)]
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def convert(source,destination,width,height,residual_layers):
    """Copy-only conversion of an existing complete drawing; native data retained."""
    source=Path(source);destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    if not(0<width<=32768 and 0<height<=32768 and width*height<=600_000_000):raise ValueError('Canvas limit exceeded')
    destination.mkdir(parents=True)
    shutil.copyfile(source,destination/'diagnostic-original.dxf')
    doc=ezdxf.readfile(source);model=doc.modelspace();groups=defaultdict(list);removed=[];retained={}
    for entity in model:
        layer=entity.dxf.layer
        if layer in ARCHIVE:
            removed.append(entity.dxf.handle);continue
        box=pixel_box(entity,width,height) if entity.dxftype()=='SOLID' and layer in residual_layers else None
        if box is not None:
            if entity.dxf.get('invisible',0):raise ValueError('Mixed invisible residual entities require separate grouping')
            groups[layer].append(box);removed.append(entity.dxf.handle)
        else:retained[entity.dxf.handle]=snapshot(entity)
    block_snapshot={block.name:{e.dxf.handle:snapshot(e) for e in block} for block in doc.blocks if not block.name.startswith('*Model_Space')}
    for handle in removed:model.delete_entity(doc.entitydb[handle])
    if APPID not in doc.appids:doc.appids.new(APPID)
    records=[];total_vertices=0
    for layer,rectangles in sorted(groups.items()):
        components=rings(rectangles)
        for loops in components:
            hatch=model.add_hatch(color=256,dxfattribs={'layer':layer,'hatch_style':0})
            for ring in loops:
                hatch.paths.add_polyline_path([(x-.5,height-.5-y) for x,y in ring],is_closed=True,flags=1 if area(ring)>0 else 0)
            hatch.set_xdata(APPID,[(1000,'unrecognised_source_ink'),(1000,'foreground4_background8')])
            total_vertices+=sum(len(r) for r in loops)
        if total_vertices>MAX_VERTICES:raise ValueError('Page vertex budget exceeded')
        records.append(dict(layer=layer,input_SOLID=len(rectangles),output_HATCH=len(components),vertices=sum(len(r) for c in components for r in c),
                            pixel_area=sum((b-t)*sum(r-l for l,r in spans) for t,b,spans in bands(rectangles))))
    target=destination/'working.dxf';doc.saveas(target)
    if target.stat().st_size>2*1024**3:raise ValueError('Output budget exceeded')
    reopened=ezdxf.readfile(target);audit=reopened.audit()
    if audit.errors or audit.fixes:raise ValueError('Working DXF requires repair')
    for handle,value in retained.items():
        if snapshot(reopened.entitydb[handle])!=value:raise ValueError('Native entity changed: '+handle)
    for name,entities in block_snapshot.items():
        if {e.dxf.handle:snapshot(e) for e in reopened.blocks[name]}!=entities:raise ValueError('Native block changed')
    decoded=defaultdict(list)
    for entity in reopened.modelspace().query('HATCH'):
        if not entity.has_xdata(APPID):continue
        loops=[]
        for path in entity.paths:
            ring=[]
            for x,y,bulge in path.vertices:
                if bulge:raise ValueError('Unexpected curved residual boundary')
                raw=(x+.5,height-.5-y);p=tuple(round(v) for v in raw)
                if any(abs(a-b)>1e-6 for a,b in zip(raw,p)):raise ValueError('Residual ring moved off pixel grid')
                ring.append(p)
            loops.append(ring)
        decoded[entity.dxf.layer].extend(scan_rings(loops))
    for layer,rectangles in groups.items():
        # Union all connected-region scans independently after DXF roundtrip.
        reconstructed=[(l,t,r,b) for t,b,spans in decoded[layer] for l,r in spans]
        if canonical(bands(rectangles))!=canonical(bands(reconstructed)):raise ValueError('Residual pixel XOR is nonzero')
    remaining=[e.dxf.handle for e in reopened.modelspace().query('SOLID') if e.dxf.layer in residual_layers and pixel_box(e,width,height) is not None]
    if remaining:raise ValueError('Pixel SOLID remains in working modelspace')
    receipt=dict(schema='compact-residual/3',boundary_representation='disjoint_interior_rectangle_paths_per_foreground4_component',source_sha256=sha(source),working_sha256=sha(target),diagnostic_sha256=sha(destination/'diagnostic-original.dxf'),
        layers=records,retained_native_entities=len(retained),native_blocks_unchanged=True,source_pixel_XOR=0,
        foreground_connectivity=4,background_connectivity=8,vertices=total_vertices,remaining_pixel_SOLID=0,
        audit_errors=0,audit_fixes=0,recognised_geometry_gain=False,physical_units_confirmed=False)
    (destination/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8',newline='\n')
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True,help='Existing complete C12 report.json; source files are read only')
    parser.add_argument('--output',type=Path,required=True,help='New separate output directory')
    args=parser.parse_args();report_path=args.report.resolve();report=json.loads(report_path.read_text(encoding='utf-8'))
    if args.output.exists():raise FileExistsError(args.output)
    if any(p.get('status') in ('failed','error','partial','incomplete') for p in report['pages']):raise ValueError('Complete C12 pages required')
    args.output.mkdir(parents=True)
    shutil.copyfile(report_path,args.output/'source-report.json')
    residual_layers={'PART_CV','DIMENSION_LINES_CV','EXTENSION_LINES_CV','LEADERS_CV','AXES_CV','TEXT_INK','FRAME_CV','TITLE_GRID_CV','HATCH_STROKES_CV','GEOMETRY_CV','THIN_GEOMETRY_CV','UNRESOLVED_INK'}
    receipts=[]
    for page in report['pages']:
        source=(report_path.parent/page['artifacts']['dxf']).resolve()
        if not source.is_relative_to(report_path.parent):raise ValueError('DXF path escapes source report')
        receipts.append(convert(source,args.output/f"page-{page['page_index']+1:03d}",*page['demo_export']['working_size_px'],residual_layers))
    (args.output/'conversion.json').write_text(json.dumps(dict(source_report_sha256=sha(report_path),receipts=receipts,
        original_source_sha256=report['source_sha256'],recognition_gain=False,Web_profile_changed=False),indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(status='converted',pages=len(receipts),output=str(args.output))))


if __name__=='__main__':main()
