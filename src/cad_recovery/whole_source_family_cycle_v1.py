"""Install the observed-cycle candidate only inside a serial isolated child."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from . import native_cad_layers_candidate_v2 as layers
from . import cad_axis_candidate_export_v1 as geometry_export
from .source_family_cycle_v1 import apply,head_context
from .source_cycle_role_guard_v1 import apply as role_guard
from .native_annotation_plan_v1 import compile_annotations
from .pipeline import write_json


@contextmanager
def whole_source_family_cycle():
    previous=layers.export_candidate
    def export(packet,annotations,target,*,protected=None,render=True):
        context=head_context(packet['gray'],annotations['heads'],compile_annotations(packet,annotations)['protection'])
        assemble=geometry_export.assemble;captured=[]
        def assembly(gray,geometry,*,roles,protected):
            baseline=assemble(gray,geometry,roles=roles,protected=protected)
            result=apply(baseline,gray,geometry,roles=roles,protected=protected,context=context)
            captured.append(result['source_family_cycles'])
            return result
        with patch.object(geometry_export,'assemble',assembly),patch.object(geometry_export,'role_guard',role_guard):
            report=previous(packet,annotations,target,protected=protected,render=render)
        if len(captured)!=1:raise ValueError('One source-cycle assembly required per page')
        report['source_family_cycles']=captured[0]
        write_json(Path(target).with_name('source-family-cycles.json'),captured[0])
        write_json(Path(target).with_suffix('.json'),report)
        return report
    with patch.object(layers,'export_candidate',export):yield
