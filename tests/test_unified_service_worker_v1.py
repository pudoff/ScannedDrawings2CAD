from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import Mock
import json
import shutil
import subprocess
import sys

import pytest

from cad_recovery.publication_queue_v1 import Outcome
from cad_recovery.service_unified_v1.queue import Queue
from cad_recovery import unified_service_pipeline_v1 as pipeline
from cad_recovery.service_profiles_v9.storage import Storage
from cad_recovery.runtime_progress_v4 import Progress


def record():
    run = {key:uuid4() for key in ('id','owner','job_id')}
    run.update(version=1, options={'profile':'native_cad_unified_draft','_profile_binding':{'sha256':'a'*64}})
    manifest = {'path':f"attempts/{run['id']}/{run['owner']}/result-manifest.json",'sha256':'b'*64}
    return run,manifest,{'processing_profile':run['options']['_profile_binding']}


@pytest.mark.parametrize('outcomes,observed,writes,reads,success',[
    ([Outcome(accepted=True)],False,1,0,True),
    ([Outcome(error=RuntimeError(),rollback_confirmed=True),Outcome(accepted=True)],False,2,0,True),
    ([Outcome(error=RuntimeError(),stage='commit')],True,1,1,True),
    ([Outcome(accepted=False)],True,1,1,True),
    ([Outcome(accepted=False)],False,1,1,False),
])
def test_publication_preserves_exact_receipt_and_retry_policy(outcomes,observed,writes,reads,success):
    queue=Queue(SimpleNamespace())
    queue._publish_once=Mock(side_effect=outcomes)
    queue._observe=Mock(return_value=observed)
    run,manifest,summary=record()
    original=json.dumps(run,default=str,sort_keys=True)
    assert queue.finish(run,manifest=manifest,summary=summary,
                        deadline=datetime.now(timezone.utc)+timedelta(seconds=30)) is success
    assert queue._publish_once.call_count==writes and queue._observe.call_count==reads
    assert json.dumps(run,default=str,sort_keys=True)==original
    assert queue._publish_once.call_args.args[0] is run


def test_unknown_commit_never_replays_even_when_readback_unavailable():
    queue=Queue(SimpleNamespace())
    uncertain=RuntimeError('unknown COMMIT')
    queue._publish_once=Mock(return_value=Outcome(error=uncertain,stage='commit'))
    queue._observe=Mock(side_effect=OSError('read unavailable'))
    run,manifest,summary=record()
    with pytest.raises(RuntimeError,match='unknown COMMIT'):
        queue.finish(run,manifest=manifest,summary=summary,deadline=datetime.now(timezone.utc)+timedelta(seconds=30))
    assert queue._publish_once.call_count==1 and queue._observe.call_count==1


@pytest.mark.parametrize('mutation',['legacy','manifest','summary','deadline'])
def test_unqualified_publication_never_issues_write(mutation):
    queue=Queue(SimpleNamespace());queue._publish_once=Mock()
    run,manifest,summary=record();deadline=datetime.now(timezone.utc)+timedelta(seconds=30)
    if mutation=='legacy':run['options']['profile']='native_cad_c12_experimental'
    if mutation=='manifest':manifest['path']='attempts/other/result-manifest.json'
    if mutation=='summary':summary['processing_profile']={'sha256':'c'*64}
    if mutation=='deadline':deadline=datetime.now()
    with pytest.raises(ValueError):queue.finish(run,manifest=manifest,summary=summary,deadline=deadline)
    queue._publish_once.assert_not_called()


@pytest.fixture
def adapted(tmp_path,monkeypatch):
    root=tmp_path/'package';root.mkdir()
    storage=root/'artifacts/storage';storage.mkdir(parents=True)
    source=storage/'source.png';source.write_bytes(b'original PNG fixture')
    attempt=storage/'attempts/a/b';attempt.mkdir(parents=True)
    binding={'name':'native_cad_unified_draft','sha256':'a'*64}
    options={'profile':binding['name'],'render_dpi':120.,'image_dpi':None,'rotation_deg':0}
    request=dict(source=str(source),output=str(attempt/'output'),options=options,
                 input_sha256=pipeline.digest(source),profile_binding=binding,
                 _artifact_storage=str(storage),_worker_identity={k:str(uuid4()) for k in ('request_id','job_id','run_id','attempt_id')}|{'version':1})
    monkeypatch.setattr(pipeline,'ROOT',root)
    monkeypatch.setattr(pipeline,'validate_binding',lambda name,value:binding)
    monkeypatch.setattr(pipeline,'verify',lambda:dict(runtime_index_sha256='d'*64,imported_files=[]))

    def numerical_run(argv,**kwargs):
        assert argv[1:4]==['-I','-S','-B']
        assert 'CAD_RUNTIME_PROGRESS' not in kwargs['env']
        child=json.loads(Path(argv[-1]).read_text('utf8'))
        output=Path(child['output']);(output/'private/base').mkdir(parents=True)
        (output/'private/base/evidence-inventory.json').write_text('{}')
        (output/'page-001.dxf').write_bytes(b'unchanged native DXF')
        report=dict(status='needs_review',source_sha256=request['input_sha256'],processing_profile=child['profile_binding'],
                    processing_options=child['options'],page_count=1,limitations=['review'],pages=[dict(page_index=0,status='ok')])
        pipeline.write_json(output/'report.json',report)
        files=Storage(SimpleNamespace(root=output.parent))
        manifest=files.seal(output.parent,dict(status='needs_review',page_count=1,processing_profile=binding))
        pipeline.write_json(output.parent/'unified-result.json',dict(complete=True,source_sha256=request['input_sha256'],
            profile_sha256=binding['sha256'],manifest=manifest))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(pipeline.subprocess,'run',numerical_run)
    return request,attempt,source,numerical_run


def test_adapter_keeps_numerical_geometry_options_and_nested_seals(adapted):
    request,attempt,source,_=adapted
    request['options']['rotation_deg']=90
    request['options']['render_dpi']=180.
    pipeline.execute(request,Progress(attempt/'progress.json'))
    assert (attempt/'output/page-001.dxf').read_bytes()==(attempt/'numerical/output/page-001.dxf').read_bytes()
    assert (attempt/'output/private/base/evidence-inventory.json').exists()
    numerical=json.loads((attempt/'numerical/output/report.json').read_text('utf8'))
    service=json.loads((attempt/'output/report.json').read_text('utf8'))
    assert 'service_runtime_binding' not in numerical
    assert service['processing_profile']==numerical['processing_profile']==request['profile_binding']
    assert service['processing_options']==numerical['processing_options']==request['options']
    files=Storage(SimpleNamespace(root=Path(request['_artifact_storage'])))
    receipt=json.loads((attempt/'sealed-result.json').read_text('utf8'))
    assert receipt['identity']==request['_worker_identity']
    files.manifest(dict(status='completed',manifest=receipt['manifest']))
    assert (attempt/'runtime-after-seal.json').exists()


@pytest.mark.parametrize('fault',['source','manifest','profile','options','sealed_file','runtime','schema','duplicate'])
def test_adapter_rejects_late_changes_before_publication(adapted,monkeypatch,fault):
    request,attempt,source,original=adapted
    def changed(*args,**kwargs):
        result=original(*args,**kwargs)
        numerical=attempt/'numerical'
        if fault=='source':source.write_bytes(b'changed source')
        elif fault=='manifest':
            path=numerical/'unified-result.json';value=json.loads(path.read_text('utf8'))
            value['manifest']['path']='other/result-manifest.json';pipeline.write_json(path,value)
        elif fault=='sealed_file':(numerical/'output/page-001.dxf').write_bytes(b'changed DXF')
        elif fault in ('schema','duplicate'):
            path=numerical/'result-manifest.json';value=json.loads(path.read_text('utf8'))
            if fault=='schema':value['schema_version']='service-result/1.0'
            else:value['inventory'].append(value['inventory'][0])
            pipeline.write_json(path,value)
            receipt=json.loads((numerical/'unified-result.json').read_text('utf8'))
            receipt['manifest']['sha256']=pipeline.digest(path)
            pipeline.write_json(numerical/'unified-result.json',receipt)
        elif fault in ('profile','options'):
            path=numerical/'output/report.json';value=json.loads(path.read_text('utf8'))
            value['processing_profile' if fault=='profile' else 'processing_options']={}
            pipeline.write_json(path,value)
        return result
    monkeypatch.setattr(pipeline.subprocess,'run',changed)
    if fault=='runtime':monkeypatch.setattr(pipeline,'verify',Mock(side_effect=[dict(runtime_index_sha256='a'),dict(runtime_index_sha256='b')]))
    with pytest.raises(ValueError):pipeline.execute(request,Progress(attempt/'progress.json'))
    assert not (attempt/'sealed-result.json').exists()


def test_changed_copy_cannot_be_resealed_as_fresh_service_result(adapted,monkeypatch):
    request,attempt,_,_=adapted
    original=shutil.copytree
    def changed(*args,**kwargs):
        value=original(*args,**kwargs)
        (Path(args[1])/'page-001.dxf').write_bytes(b'replaced during copying')
        return value
    monkeypatch.setattr(pipeline.shutil,'copytree',changed)
    with pytest.raises(ValueError):pipeline.execute(request,Progress(attempt/'progress.json'))
    assert not (attempt/'sealed-result.json').exists()


def test_real_child_bootstrap_preserves_spaces_and_isolation(tmp_path):
    root = tmp_path / 'Installed Service With Spaces'
    script = root / 'scripts/service_unified_v1.py'
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / 'scripts/service_unified_v1.py', script)
    package = root / 'src/cad_recovery'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (package / 'unified_service_pipeline_v1.py').write_text('def execute(*args): pass\n')
    (package / 'child_lifecycle_v1.py').write_text(
        'import json, sys\n'
        'def child_main(path, execute):\n'
        ' assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode\n'
        ' assert path.name == "request with spaces.json"\n'
        ' assert json.loads(path.read_text())["sentinel"] == 17\n'
        ' raise SystemExit(23)\n')
    request = root / 'request with spaces.json'
    request.write_text('{"sentinel":17}')
    # Real unisolated parent -> isolated child, not a mocked exec invocation.
    result = subprocess.run([sys.executable, '-B', str(script), '--request', str(request)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 23, result.stdout + result.stderr
