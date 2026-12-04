"""Complete CAD input domain with unchanged assembler code and live hook bindings.

Used only by a serial candidate child. A fresh function namespace copies the
currently installed Fitter/merge hooks, overriding only the input-capacity policy.
Frozen function code, numerical helpers and module dictionaries are not changed.
"""
from contextlib import contextmanager,ExitStack
from copy import deepcopy
from pathlib import Path
from types import FunctionType
from unittest.mock import patch
import numpy as np
from .continued_interval_support_v1 import checkpoint,context
from .cv_failure_diagnostics_v1 import SourcePathsIncomplete,CODE
from .runtime_io_v1 import atomic_json

MAX_CANDIDATES=65535
MAX_POINTS=2000000


def domain(gray,geometry):
    if gray.ndim!=2 or gray.dtype!=np.uint8 or not 0<gray.size<=4194304:raise ValueError('Bounded CAD raster required')
    if len(geometry)>MAX_CANDIDATES:raise ValueError('CAD candidate capacity')
    if len({c['id'] for c in geometry})!=len(geometry):raise ValueError('Duplicate CAD source IDs')
    total=0
    for candidate in geometry:
        checkpoint('CAD_domain_validation')
        p=np.asarray(candidate.get('support_points',candidate.get('points_px')),float)
        if p.ndim!=2 or p.shape[1]!=2 or not len(p) or not np.isfinite(p).all() or not np.array_equal(p,np.rint(p)):
            raise ValueError('Observed finite integer CAD support required')
        total+=len(p)
        if total>MAX_POINTS:raise ValueError('CAD source point budget')
        if (p<0).any() or (p[:,0]>=gray.shape[1]).any() or (p[:,1]>=gray.shape[0]).any():raise ValueError('CAD support outside source')
        lo,hi=candidate['source_index_interval']
        if type(lo) is not int or type(hi) is not int or lo<0 or hi-lo+1!=len(p):raise ValueError('CAD source index differs')
    return dict(candidates=len(geometry),source_points=total,owner_map_dtype='int32',maximum_candidates=MAX_CANDIDATES)


def invoke_complete(operation,gray,geometry,**kwargs):
    facts=domain(gray,geometry)
    namespace=operation.__globals__.copy()
    policy=deepcopy(namespace['POLICY']);policy['maximum_candidates']=MAX_CANDIDATES
    namespace['POLICY']=policy
    function=FunctionType(operation.__code__,namespace,operation.__name__,operation.__defaults__,operation.__closure__)
    function.__kwdefaults__=operation.__kwdefaults__
    result=function(gray,geometry,**kwargs)
    result['input_domain_continuation']=dict(version='1.0',**facts,
        original_maximum_candidates=operation.__globals__['POLICY']['maximum_candidates'],
        numerical_assembler_code_unchanged=True)
    return result


@contextmanager
def whole_cad_domain(request,folder,*,cancelled=None):
    from . import cad_object_assembly_v1 as first,cad_object_assembly_v5 as current,cad_object_export_v1 as export
    calls=[];folder=Path(folder)
    def wrapper(stage,operation):
        def assemble(gray,geometry,**kwargs):
            with context(cancelled=cancelled):
                result=invoke_complete(operation,gray,geometry,**kwargs)
            row=dict(stage=stage,domain=result['input_domain_continuation'],objects=result['object_count'],
                complete=result.get('search_complete',True),fit_calls=result.get('fit_calls'),
                source_edges=result.get('source_edges'),source_edge_partition_exact=result.get('source_edge_partition_exact'),
                input_immutable=result['input_immutable'],kind_counts=result['kind_counts'])
            family=result.get('circle_families',{})
            row['circle_families']={k:v for k,v in family.items() if k!='groups'}
            row['circle_family_group_count']=len(family.get('groups',[]))
            calls.append(row);atomic_json(folder/'cad-domain.json',dict(schema_version='whole-CAD-domain/1.0',calls=calls))
            if not row['complete']:
                diagnostic=dict(schema_version='cv-stage-failure/1.0',code=CODE,stage=stage,reason='CAD_assembly_search_incomplete',
                    counters=row,input_sha256=request['input_sha256'],identity=request['_worker_identity'],
                    intake_succeeded=True,conversion_completed=False)
                atomic_json(folder/'cv-stage-failure.json',diagnostic)
                raise SourcePathsIncomplete(diagnostic)
            return result
        return assemble
    one=wrapper('CAD_legacy_assembly',first.assemble);five=wrapper('CAD_current_assembly',current.assemble)
    with ExitStack() as stack:
        for module,name,function in ((first,'assemble',one),(export,'assemble',one),(current,'assemble',five)):
            stack.enter_context(patch.object(module,name,function))
        yield calls
