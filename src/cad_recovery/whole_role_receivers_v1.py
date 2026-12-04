"""Opt-in role receivers for complete, source-bound interval packets."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch

from .continued_interval_support_v1 import context
from .cv_failure_diagnostics_v1 import SourcePathsIncomplete,CODE
from .role_packet_domain_v1 import validate_packet
from .runtime_io_v1 import atomic_json


@contextmanager
def whole_role_receivers(request,folder,*,cancelled=None):
    from . import local_role_guard_v1 as local1,local_role_guard_v2 as local2,local_role_guard_v3 as local3
    from . import boundary_role_overlay_v2 as boundary2,source_chain_profile_v1 as routes,contact_role_overlay_v2 as contact
    from . import source_chain_profile_v2 as routes2
    from .continued_local_guard_v1 import analyze as first
    from .continued_local_guard_v2 import analyze as second
    from .continued_boundary_overlay_v1 import analyze as boundary
    from .continued_supported_overlay_v1 import analyze as supported
    calls=[];folder=Path(folder)

    def wrapper(stage,operation,local=False):
        def analyze(gray,previous,*args,**kw):
            domain=validate_packet(previous,gray)
            with context(cancelled=cancelled) as audit:
                try:value=operation(gray,previous,*args,**kw)
                except BaseException:
                    atomic_json(folder/'receiver-interrupted.json',dict(stage=stage,domain=domain,audit=audit,complete=False))
                    raise
            complete=not (value['local']['search_incomplete'] or value['hybrid']['search_incomplete']) if local else not value['search_incomplete']
            row=dict(stage=stage,domain=domain,complete=complete,audit=audit)
            if local:
                row.update(roles=value['local']['role_counts'],hybrid_roles=value['hybrid']['role_counts'],
                    dimension_chains=len(value['hybrid']['dimension_chains']),
                    protected_baseline_unchanged=value['hybrid']['protected_baseline_classes_unchanged'])
            calls.append(row)
            atomic_json(folder/'role-receivers.json',dict(schema_version='whole-role-receivers/1.0',calls=calls))
            if not complete:
                diagnostic=dict(schema_version='cv-stage-failure/1.0',code=CODE,stage=stage,
                    reason='receiver_substage_incomplete',counters=domain,audit=audit,
                    input_sha256=request['input_sha256'],identity=request['_worker_identity'],
                    intake_succeeded=True,conversion_completed=False)
                atomic_json(folder/'cv-stage-failure.json',diagnostic)
                raise SourcePathsIncomplete(diagnostic)
            return value
        return analyze

    one=wrapper('local_role_guard_v1',first,True);two=wrapper('local_role_guard_v2',second,True)
    three=wrapper('local_role_guard_v3',second,True)
    with ExitStack() as stack:
        for module,name,function in ((local1,'analyze',one),(local2,'analyze',two),(local3,'analyze',three),
            (routes,'local_analyze',two),(boundary2,'previous_analyze',wrapper('boundary_overlay_v1',boundary)),
            (routes2,'local_analyze',three),(contact,'previous_analyze',wrapper('supported_role_overlay_v1',supported))):
            stack.enter_context(patch.object(module,name,function))
        yield calls
