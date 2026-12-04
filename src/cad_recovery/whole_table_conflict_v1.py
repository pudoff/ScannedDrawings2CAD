"""Carry actual region witnesses into final CV roles before native CAD export.

Install only in an isolated serial child; no shared request-server mutations.
"""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from . import continued_source_region_roles_v1 as regions
from . import experimental_cv_v1 as cv
from .source_owned_table_conflict_v1 import bind_evidence,reconcile
from .pipeline import write_json


@contextmanager
def whole_table_conflict():
    region_analyze=regions.analyze;cv_analyze=cv.analyze;captured=[]

    def capture(gray,graph,roles,*,authority=None):
        value=region_analyze(gray,graph,roles,authority=authority)
        captured.append((graph,roles.copy(),authority,bind_evidence(gray,graph,roles,value)))
        return value

    def analyze(source,folder):
        captured.clear()
        value=cv_analyze(source,folder)
        if len(captured)!=1:raise ValueError('One source-bound table evidence pass required per page')
        graph,raw,authority,evidence=captured.pop()
        roles,proof=reconcile(value['gray'],graph,raw,value['roles'],evidence,authority=authority)
        value['roles']=roles
        value['summary']['role_pixels']={str(int(k)):int(v) for k,v in zip(*np.unique(roles,return_counts=True))}
        value['summary']['table_role_conflict']=dict(version='1.0',pixels_withdrawn=proof['pixels_withdrawn'],
            source_pixels_erased=0,table_role_promotions=0)
        folder=Path(folder)
        Image.fromarray(roles).save(folder/'roles.png')
        write_json(folder/'summary.json',value['summary'])
        write_json(folder/'table-role-context.json',evidence)
        write_json(folder/'table-role-conflict.json',proof)
        return value

    with patch.object(regions,'analyze',capture),patch.object(cv,'analyze',analyze):
        yield
