"""Axis receiver for the existing 16384-object CAD domain, unchanged geometry.

Only capacity checks change. The original pair/sample/axis limits and all
numerical acceptance rules remain; incomplete work still discards proposals.
"""
from contextlib import contextmanager
from copy import deepcopy
from types import FunctionType
from unittest.mock import patch
import numpy as np
from . import cad_axis_pattern_v5 as previous
from .continued_interval_support_v1 import checkpoint

MAX_OBJECTS=16384
MAX_POINTS=2000000


def apply(assembly,gray,roles,geometry,heads=(),*,protected=None,text_protection=None):
    if gray.ndim!=2 or gray.dtype!=np.uint8 or not 0<gray.size<=4000000:
        raise ValueError('Bounded uint8 axis source required')
    if len(assembly['objects'])>MAX_OBJECTS:raise ValueError('Axis input object capacity')
    total=0
    for obj in assembly['objects']:
        checkpoint('axis_input_domain')
        points=np.asarray(obj['support_points'],float)
        if (points.ndim!=2 or points.shape[1]!=2 or not len(points) or not np.isfinite(points).all()
                or not np.array_equal(points,np.rint(points)) or (points<0).any()
                or (points[:,0]>=gray.shape[1]).any() or (points[:,1]>=gray.shape[0]).any()):
            raise ValueError('Finite observed axis support required')
        total+=len(points)
        if total>MAX_POINTS:raise ValueError('Axis source point budget')
    namespace=previous.apply.__globals__.copy();policy=deepcopy(previous.POLICY)
    policy.update(maximum_candidates=MAX_OBJECTS,maximum_support_candidates=MAX_OBJECTS,
        version='whole-axis-domain/1.0',broadphase_pair_ceiling=MAX_OBJECTS*MAX_OBJECTS)
    namespace['POLICY']=policy
    class Supports(previous.CollinearSupports):
        def query(self,*args,**kwargs):
            checkpoint('axis_source_seed')
            return super().query(*args,**kwargs)
    namespace['CollinearSupports']=Supports
    operation=previous.apply
    function=FunctionType(operation.__code__,namespace,operation.__name__,operation.__defaults__,operation.__closure__)
    function.__kwdefaults__=operation.__kwdefaults__
    value=function(assembly,gray,roles,geometry,heads,protected=protected,text_protection=text_protection)
    value['axis_input_domain_continuation']=dict(version='1.0',input_objects=len(assembly['objects']),
        source_points=total,maximum_objects=MAX_OBJECTS,original_candidate_limit=previous.POLICY['maximum_candidates'],
        original_support_limit=previous.POLICY['maximum_support_candidates'],
        pair_limit_unchanged=policy['maximum_pair_checks'],numerical_detector_code_unchanged=True)
    return value


@contextmanager
def whole_axis_domain():
    from . import cad_axis_contract_v1 as contract
    with patch.object(contract,'detect',apply):yield
