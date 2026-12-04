"""Isolated graph continuation shared by both legacy source consumers."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from .resumable_source_paths_v1 import Cursor
from .runtime_io_v1 import atomic_json


@contextmanager
def continued_sources(request, folder, *, quantum=4096, cancelled=None):
    """Dedicated single-job child only. Preserve legacy source_paths API."""
    from . import simplification_qa_v1 as source
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    calls=[]

    def graph(skeleton):
        ordinal=len(calls)
        context=dict(source_sha256=request['input_sha256'],
            options=request.get('options',{}),coordinate_system='local_skeleton_pixel_centres',
            local_to_original='resolved_by_input_adapter_not_graph_traversal')
        try:
            cursor=Cursor(skeleton,context=context)
        except ValueError as error:
            if str(error)!='skeleton_pixel_budget':raise
            return [],dict(search_incomplete=True,reason='skeleton_pixel_budget',pixels=int((skeleton>0).sum()))
        while not cursor.complete:
            try:cursor.advance(quantum,cancelled=cancelled)
            except BaseException:
                atomic_json(folder/f'source-{ordinal:02d}-checkpoint.json',cursor.checkpoint())
                raise
        rows=cursor.paths()
        # Legacy source_paths adds isolated pixels itself. Returning them here
        # would duplicate isolated observations and renumber subsequent paths.
        rows=[{k:p[k] for k in ('points','closed','start_degree','end_degree')}
              for p in rows if len(p['points'])>1]
        stats=cursor.stats()
        stats.update(isolated_pixels=len(cursor.state['isolated']),
            junction_pixels=sum(len(n)>=3 for n in cursor.neighbors))
        calls.append(dict(call=ordinal,stats=stats,skeleton_sha256=cursor.binding['skeleton_sha256'],
            graph_sha256=cursor.binding['graph_sha256'],binding=cursor.binding))
        atomic_json(folder/'source-continuation.json',dict(schema_version='continued-source-inputs/1.0',
            calls=calls,full_conversion=False,production_admitted=False))
        return rows,stats

    with patch.object(source,'graph_paths',graph):
        yield calls
