"""One actual exporter call; barrier is after the output preflight check."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import sys

import ezdxf
from cad_recovery import exporter
from cad_recovery.schema import DrawingGraph,Line,Page,Source


def run(a):
    source=Path(a.source);ready=Path(a.ready);go=Path(a.go)
    original_new=ezdxf.new
    def synchronized_new(*args,**kwargs):
        doc=original_new(*args,**kwargs)
        ready.write_text('past preflight',encoding='utf-8')
        limit=time.monotonic()+45
        while not go.exists():
            if time.monotonic()>limit:raise TimeoutError('Parent did not release race barrier')
            time.sleep(.02)
        return doc
    ezdxf.new=synchronized_new
    graph=DrawingGraph(source=Source(path=source.name,sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        page_index=0,method='synthetic concurrency control'),
        page=Page(width_mm=210,height_mm=297,size_source='user',kind='vector',model_per_paper=1,scale_source='synthetic'),
        primitives=[Line(id='line',source_ref='synthetic',start=(0,0),end=(10+a.worker,0))])
    result=exporter.export_dxf(graph,Path(a.output))
    with Path(a.report).open('x',encoding='utf-8') as stream:
        json.dump(dict(worker=a.worker,optimization=sys.flags.optimize,exporter_module=str(Path(exporter.__file__).resolve()),report=result),stream,ensure_ascii=False,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('source','output','ready','go','report'):p.add_argument('--'+arg,required=True)
    p.add_argument('--worker',type=int,required=True)
    run(p.parse_args())
