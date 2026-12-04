"""Continue all observed local-width components; preserve hard work limits."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from .continued_interval_support_v1 import context
from .runtime_io_v1 import atomic_json


@contextmanager
def whole_width_heads(request,folder,*,cancelled=None):
    from . import local_width_heads_v1 as original
    from .continued_local_width_heads_v1 import search
    calls=[]
    def execute(gray,*args,**kwargs):
        with context(cancelled=cancelled):value=search(gray,*args,**kwargs)
        calls.append(dict(complete=not value['search_incomplete'],analysis=value['analysis']))
        atomic_json(Path(folder)/'width-head-continuation.json',dict(schema_version='width-head-continuation/1.0',calls=calls))
        return value
    with patch.object(original,'search',execute):yield calls
