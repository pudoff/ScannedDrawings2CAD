"""Observe remaining CV completeness flags without changing numeric results."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch
from .runtime_io_v1 import atomic_json
from .cv_failure_diagnostics_v1 import SourcePathsIncomplete,CODE


def finite_diagnostics(value):
    """Keep counters/limits only; do not copy source images or predictions."""
    if isinstance(value,dict):return {k:finite_diagnostics(v) for k,v in value.items() if k not in ('mask','pixel_roles','owner')}
    if isinstance(value,(list,tuple)):return [finite_diagnostics(v) for v in value[:256]]
    if isinstance(value,(str,int,float,bool)) or value is None:return value
    return type(value).__name__


@contextmanager
def cv_completeness_audit(request,folder):
    from . import source_chain_profile_v2 as heads,native_frame_v1 as native,open_reference_context_v2 as references
    import run_head_recall_v1 as recall
    calls=[];folder=Path(folder)
    def record(stage,complete,diagnostics):
        calls.append(dict(stage=stage,complete=bool(complete),diagnostics=finite_diagnostics(diagnostics)))
        atomic_json(folder/'cv-completeness.json',dict(schema_version='cv-completeness/1.0',calls=calls))
    previous_heads=heads.diagnostic_heads
    previous_infer=recall.infer
    previous_native=native.refine
    previous_refs=references.filter_context
    def diagnostic_heads(*args,**kwargs):
        result=previous_heads(*args,**kwargs)
        record('diagnostic_heads',not result['search_incomplete'],result['analysis'])
        return result
    def infer(*args,**kwargs):
        result=previous_infer(*args,**kwargs)
        for stage,value,complete_key in zip(('head_localization','head_source_context','curved_head_detector'),result[:3],('search_incomplete','complete','complete')):
            complete=not value[complete_key] if complete_key=='search_incomplete' else value[complete_key]
            record(stage,complete,{k:value[k] for k in ('audit','analysis','limits') if k in value})
        return result
    def refine(*args,**kwargs):
        result=previous_native(*args,**kwargs)
        source=kwargs.get('source') or {}
        record('native_frame',result['complete'],dict(result={k:result[k] for k in ('audit','analysis','limits','complete') if k in result},
            source={k:source[k] for k in ('audit','analysis','limits','complete','diagnostics','records') if k in source}))
        return result
    def filter_context(*args,**kwargs):
        result=previous_refs(*args,**kwargs)
        record('open_reference_context',not result['search_incomplete'],{k:result[k] for k in ('reference_context_audit','part_structure_audit') if k in result})
        return result
    with ExitStack() as stack:
        for module,name,function in ((heads,'diagnostic_heads',diagnostic_heads),(recall,'infer',infer),
            (native,'refine',refine),(references,'filter_context',filter_context)):
            stack.enter_context(patch.object(module,name,function))
        yield calls
        failed=[r for r in calls if not r['complete']]
        if failed:
            diagnostic=dict(schema_version='cv-stage-failure/1.0',code=CODE,stage=failed[0]['stage'],
                reason='cv_substage_incomplete',failed_stages=failed,input_sha256=request['input_sha256'],
                identity=request['_worker_identity'],intake_succeeded=True,conversion_completed=False)
            atomic_json(folder/'cv-stage-failure.json',diagnostic)
            raise SourcePathsIncomplete(diagnostic)
