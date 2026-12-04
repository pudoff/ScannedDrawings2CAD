"""Install the whole global interval domain only inside a candidate child."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from .continued_interval_support_v1 import context
from .cv_failure_diagnostics_v1 import SourcePathsIncomplete,CODE
from .runtime_io_v1 import atomic_json


@contextmanager
def whole_interval_domain(request,folder,*,cancelled=None):
    from . import interval_roles_v1 as old
    from .continued_interval_roles_v1 import analyze as candidate
    calls=[]
    def analyze(gray,geometry,source,heads,*,input_to_native,diagnostic_heads=()):
        with context(cancelled=cancelled) as audit:
            try:
                value=candidate(gray,geometry,source,heads,input_to_native=input_to_native,
                    diagnostic_heads=diagnostic_heads)
            except BaseException:
                atomic_json(Path(folder)/'interval-domain-interrupted.json',
                    dict(call=len(calls),audit=audit,geometry=len(geometry),source=len(source),complete=False))
                raise
        row=dict(call=len(calls),audit=audit,geometry=len(geometry),source=len(source),
            heads=len(heads),search_incomplete=value['search_incomplete'],
            role_counts=value['role_counts'],tracks=len(value['tracks']),
            dimension_chains=len(value['dimension_chains']))
        calls.append(row)
        atomic_json(Path(folder)/'interval-domain.json',dict(schema_version='whole-interval-domain/1.0',calls=calls))
        if value['search_incomplete']:
            diagnostic=dict(schema_version='cv-stage-failure/1.0',code=CODE,stage='interval_roles',
                reason='interval_substage_incomplete',counters=dict(geometry=len(geometry),source=len(source),heads=len(heads)),
                substages=audit,input_sha256=request['input_sha256'],identity=request['_worker_identity'],
                intake_succeeded=True,conversion_completed=False)
            atomic_json(Path(folder)/'cv-stage-failure.json',diagnostic)
            raise SourcePathsIncomplete(diagnostic)
        return value
    with patch.object(old,'analyze',analyze):yield calls
