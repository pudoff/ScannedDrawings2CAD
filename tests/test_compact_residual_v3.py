from collections import deque
from pathlib import Path
import sys

import ezdxf
import pytest

from cad_recovery.compact_residual_v3 import bands, canonical, convert, rings, scan_rings


def components(cells):
    remaining=set(cells);count=0
    while remaining:
        count+=1;todo=[remaining.pop()]
        while todo:
            x,y=todo.pop()
            for p in [(x-1,y),(x+1,y),(x,y-1),(x,y+1)]:
                if p in remaining:remaining.remove(p);todo.append(p)
    return count


def test_all_3_by_3_masks_preserve_pixels_holes_and_four_connectivity():
    for bits in range(512):
        cells={(i%3,i//3) for i in range(9) if bits&(1<<i)}
        boxes=[(x,y,x+1,y+1) for x,y in cells]
        polygons=rings(boxes)
        assert len(polygons)==components(cells)
        assert all(len(set(ring))==len(ring) for c in polygons for ring in c)
        decoded=[(l,t,r,b) for c in polygons for t,b,spans in scan_rings(c) for l,r in spans]
        assert canonical(bands(decoded))==canonical(bands(boxes)),bits


def test_large_canvas_does_not_require_pixel_allocation():
    boxes=[(0,0,30000,1),(0,18999,30000,19000),(0,1,1,18999),(29999,1,30000,18999)]
    result=rings(boxes)
    assert len(result)==1 and sum(len(r) for r in result[0])<=16
    decoded=[(l,t,r,b) for c in result for t,b,spans in scan_rings(c) for l,r in spans]
    assert canonical(bands(decoded))==canonical(bands(boxes))


def test_roundtrip_keeps_native_geometry_text_dimension_blocks_and_arrowhead(tmp_path):
    doc=ezdxf.new('R2007',setup=True);doc.units=0
    for name in ['UNRESOLVED_INK','SOURCE_INK','USEFUL']:doc.layers.new(name)
    doc.layers.get('SOURCE_INK').off();space=doc.modelspace();h=30
    for l,t,r,b in [(2,2,8,3),(2,3,3,8),(7,3,8,8),(3,7,7,8),(8,8,9,9)]:
        space.add_solid([(l-.5,h-.5-b),(r-.5,h-.5-b),(l-.5,h-.5-t),(r-.5,h-.5-t)],dxfattribs={'layer':'UNRESOLVED_INK'})
    space.add_solid([(0,0),(2,0),(1,2)],dxfattribs={'layer':'USEFUL'})
    space.add_line((1,1),(4,6));space.add_circle((12,12),2);space.add_arc((15,15),3,0,90)
    space.add_text('R10',dxfattribs={'insert':(4,12),'height':2})
    space.add_linear_dim(base=(5,25),p1=(2,20),p2=(10,20)).render()
    source=tmp_path/'source.dxf';doc.saveas(source)
    result=convert(source,tmp_path/'converted',40,h,{'UNRESOLVED_INK'})
    assert result['remaining_pixel_SOLID']==0 and result['source_pixel_XOR']==0
    assert result['layers'][0]['output_HATCH']==2
    restored=ezdxf.readfile(tmp_path/'converted/working.dxf')
    assert len(restored.modelspace().query('DIMENSION'))==1
    assert len(restored.modelspace().query('SOLID'))==1
    assert len(restored.modelspace().query('HATCH'))==2
    assert (tmp_path/'converted/diagnostic-original.dxf').read_bytes()==source.read_bytes()
    with pytest.raises(FileExistsError):convert(source,tmp_path/'converted',40,h,{'UNRESOLVED_INK'})
