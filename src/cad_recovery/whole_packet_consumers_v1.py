"""Isolated continuation for downstream consumers of a complete source packet.

Capacity adapters use the shared ownership contract. Numerical work, semantic
thresholds, known-role protections and fail-closed completeness are retained.
Only install inside a dedicated child process, never a shared request server.
"""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch

from .continued_interval_support_v1 import context
from .cv_failure_diagnostics_v1 import SourcePathsIncomplete, CODE
from .role_packet_domain_v1 import validate_packet
from .runtime_io_v1 import atomic_json


@contextmanager
def whole_packet_consumers(request,folder,*,cancelled=None):
    from . import head_junction_ownership_v1 as junction, joint_cv_profile_v1 as joint
    from . import open_reference_chains_v2 as chains
    from . import open_reference_context_v1 as context1, open_reference_context_v2 as context2
    from . import source_region_roles_v1 as regions, part_admission_v1 as part, frame_grid_guard_v1 as frame
    from .continued_head_junction_v1 import apply
    from .continued_open_reference_chains_v1 import extend
    from .continued_open_reference_context_v1 import Context
    from .continued_source_region_roles_v1 import analyze as region_analyze
    from .continued_part_admission_v1 import analyze as part_analyze
    from .continued_frame_grid_guard_v1 import analyze as frame_analyze
    calls=[];folder=Path(folder)

    def wrapper(stage,operation):
        def execute(gray,graph,*args,**kwargs):
            domain=None
            with context(cancelled=cancelled) as audit:
                try:
                    domain=validate_packet(graph,gray)
                    value=operation(gray,graph,*args,**kwargs)
                except BaseException as error:
                    atomic_json(folder/'packet-consumer-interrupted.json',dict(stage=stage,domain=domain,
                        error_type=type(error).__name__,reason=str(error)[:1000],complete=False,audit=audit))
                    raise
            complete=value.get('complete',not value.get('search_incomplete',False))
            row=dict(stage=stage,domain=domain,complete=bool(complete),continuation_audit=audit)
            for key in ('audit','junction_ownership_audit','open_reference_audit','open_reference_junction_audit'):
                if key in value:row[key]=value[key]
            for key in ('dimension_chains','open_reference_chains'):
                if key in value:row[key]=len(value[key])
            calls.append(row)
            atomic_json(folder/'packet-consumers.json',dict(schema_version='whole-packet-consumers/1.0',calls=calls))
            if not complete:
                diagnostic=dict(schema_version='cv-stage-failure/1.0',code=CODE,stage=stage,
                    reason='receiver_substage_incomplete',counters=domain,audit=row,
                    input_sha256=request['input_sha256'],identity=request['_worker_identity'],
                    intake_succeeded=True,conversion_completed=False)
                atomic_json(folder/'cv-stage-failure.json',diagnostic)
                raise SourcePathsIncomplete(diagnostic)
            return value
        return execute

    head=wrapper('head_junction_ownership',apply)
    with ExitStack() as stack:
        for module,name,function in (
            (junction,'apply',head),(joint,'junction_guard',head),
            (chains,'extend',wrapper('open_reference_chains',extend)),
            (context1,'Context',Context),(context2,'Context',Context),
            (regions,'analyze',wrapper('source_region_roles',region_analyze)),
            (part,'analyze',wrapper('part_admission',part_analyze)),
            (frame,'analyze',wrapper('frame_grid_guard',frame_analyze))):
            stack.enter_context(patch.object(module,name,function))
        yield calls
