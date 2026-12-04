"""Bind the complete track domain to the actual imported head-refinement alias."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch
from .continued_interval_support_v1 import context
from .cv_failure_diagnostics_v1 import SourcePathsIncomplete,CODE
from .runtime_io_v1 import atomic_json


@contextmanager
def whole_head_refinement(request,folder,*,cancelled=None):
    from . import head_refinement_v1 as original
    from .continued_head_refinement_v1 import refine
    import run_head_recall_v1 as actual
    calls=[];folder=Path(folder)
    def execute(gray,heads,tracks):
        with context(cancelled=cancelled):
            value=refine(gray,heads,tracks)
        row=dict(heads=len(heads),tracks=len(tracks),complete=not value['search_incomplete'],audit=value['audit'])
        calls.append(row)
        atomic_json(folder/'head-refinement.json',dict(schema_version='whole-head-refinement/1.0',calls=calls))
        if not row['complete']:
            diagnostic=dict(schema_version='cv-stage-failure/1.0',code=CODE,stage='head_refinement',
                reason='receiver_substage_incomplete',counters=dict(heads=len(heads),tracks=len(tracks)),audit=row,
                input_sha256=request['input_sha256'],identity=request['_worker_identity'],intake_succeeded=True,conversion_completed=False)
            atomic_json(folder/'cv-stage-failure.json',diagnostic)
            raise SourcePathsIncomplete(diagnostic)
        return value
    with ExitStack() as stack:
        for module in (original,actual):stack.enter_context(patch.object(module,'refine',execute))
        yield calls
