"""Install the full seed search and reject known partial seeds in one child."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from .continued_arrow_seed_v1 import search
from .continued_interval_support_v1 import context
from .runtime_io_v1 import atomic_json
from .cv_failure_diagnostics_v1 import SourcePathsIncomplete,CODE


@contextmanager
def whole_arrow_seed(request,folder,*,cancelled=None):
    from . import arrow_path_recovery_v1 as seed
    calls=[]
    def execute(*args,**kwargs):
        with context(cancelled=cancelled):value=search(*args,**kwargs)
        analysis=value['analysis']
        row=dict(complete=not value['search_incomplete'],paths_assigned=analysis['paths_assigned'],
            paths_examined=analysis['paths_examined'],sample_pixels=analysis['sample_pixels'],
            limits=analysis['limits'],continuation=analysis['continuation'])
        calls.append(row)
        atomic_json(Path(folder)/'arrow-seed-continuation.json',dict(schema_version='whole-arrow-seed/1.0',calls=calls))
        if value['search_incomplete']:
            diagnostic=dict(schema_version='cv-stage-failure/1.0',code=CODE,stage='legacy_arrow_seed',
                reason='arrow_seed_incomplete',counters=row,input_sha256=request['input_sha256'],
                identity=request['_worker_identity'],intake_succeeded=True,conversion_completed=False)
            atomic_json(Path(folder)/'cv-stage-failure.json',diagnostic)
            raise SourcePathsIncomplete(diagnostic)
        return value
    with patch.object(seed,'search',execute):yield calls
