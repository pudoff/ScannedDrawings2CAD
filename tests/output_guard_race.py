"""Synchronize two owned processes past preflight; never touch customer files."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import ezdxf
from PIL import Image

FOLDER=Path(__file__).resolve().parent
ROOT=FOLDER.parent


def run(folder,*,candidate):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    source=folder/'input/sub/scan.png';source.parent.mkdir(parents=True)
    Image.new('RGB',(16,16),'white').save(source);digest=hashlib.sha256(source.read_bytes()).hexdigest()
    target=folder/'new/result.dxf';go=folder/'GO';environment=os.environ.copy()
    paths=[str(ROOT/'src'),*os.environ.get('PYTHONPATH','').split(os.pathsep)]
    environment.update(PYTHONPATH=os.pathsep.join(p for p in paths if p),PYTHONDONTWRITEBYTECODE='1',
        PYTHONIOENCODING='utf-8',XDG_CACHE_HOME=str(folder/'cache'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    expected=(ROOT/'src/cad_recovery/exporter.py').resolve()
    children=[];logs=[]
    try:
        for i in range(2):
            log=(folder/f'worker-{i}.log').open('xb');logs.append(log)
            cmd=[sys.executable,'-B',*(['-O'] if sys.flags.optimize else []),str(FOLDER/'output_guard_race_worker.py'),'--worker',str(i),'--source',str(source),
                '--output',str(target),'--ready',str(folder/f'ready-{i}'),'--go',str(go),'--report',str(folder/f'report-{i}.json')]
            children.append(subprocess.Popen(cmd,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
        limit=time.monotonic()+45
        while not all((folder/f'ready-{i}').exists() for i in range(2)):
            if any(p.poll() is not None for p in children):raise RuntimeError('A race worker stopped before the barrier; inspect its log')
            if time.monotonic()>limit:raise TimeoutError('Race workers did not reach preflight barrier')
            time.sleep(.02)
        if target.exists():raise RuntimeError('Both calls must pass preflight before publication')
        go.write_text('release',encoding='utf-8')
        for p in children:
            if p.wait(timeout=45)!=0:raise RuntimeError('Race worker failed')
    finally:
        for p in children:
            if p.poll() is None:p.kill();p.wait(timeout=10)
        for log in logs:log.close()
    reports=[json.loads((folder/f'report-{i}.json').read_text(encoding='utf-8')) for i in range(2)]
    if not all(Path(r['exporter_module']).resolve()==expected and r['optimization']==sys.flags.optimize for r in reports):raise RuntimeError('Wrong exporter or optimization mode')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:raise RuntimeError('Source changed')
    actual=ezdxf.readfile(target);audit=actual.audit()
    if audit.errors or audit.fixes:raise RuntimeError('Actual race DXF needs repair')
    line=actual.modelspace().query('LINE').first
    if line is None:raise RuntimeError('Missing actual race geometry')
    winners=[r['worker'] for r in reports if r['report']['status']!='failed']
    result=dict(candidate=candidate,workers=reports,both_passed_preflight=True,successful_workers=winners,
        final_line_end=list(line.dxf.end),source_sha256=digest,source_unchanged=True,DXF_audit_errors=0,DXF_audit_fixes=0,
        expected_exporter_module=str(expected))
    with (folder/'result.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
    return result
