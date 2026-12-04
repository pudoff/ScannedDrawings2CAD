"""Whole glyph and curved-head components, observed by the CV audit."""
from contextlib import contextmanager,ExitStack
from pathlib import Path
from unittest.mock import patch
from .continued_interval_support_v1 import context
from .runtime_io_v1 import atomic_json


@contextmanager
def whole_head_context(request,folder,*,cancelled=None):
    from . import head_source_context_v1 as original,curved_source_heads_v1 as curved
    from .continued_head_source_context_v1 import analyze
    from .continued_curved_source_heads_v1 import search
    import run_head_recall_v1 as actual
    calls=[]
    def wrapper(stage,operation):
        def execute(*args,**kwargs):
            with context(cancelled=cancelled):value=operation(*args,**kwargs)
            calls.append(dict(stage=stage,complete=value['complete'],audit=value['audit']))
            atomic_json(Path(folder)/'head-context-continuation.json',dict(schema_version='whole-head-context/1.0',calls=calls))
            return value
        return execute
    context_analyze=wrapper('head_source_context',analyze);curved_search=wrapper('curved_head_detector',search)
    with ExitStack() as stack:
        for module,name,function in ((original,'analyze',context_analyze),(actual,'analyze',context_analyze),
            (curved,'analyze',context_analyze),(curved,'search',curved_search),(actual,'search',curved_search)):
            stack.enter_context(patch.object(module,name,function))
        yield calls
