"""Opt-in DCH diagnostics candidate. Existing runtime/bindings are unchanged."""
from contextlib import contextmanager
import copy
from pathlib import Path
from unittest.mock import patch

from .worker_contract_v1 import PUBLIC_CODES as PREVIOUS_CODES
from .runtime_io_v1 import atomic_json

CODE = 'cv_paths_incomplete'
PUBLIC_CODES = frozenset(PREVIOUS_CODES) | {CODE}
MESSAGE = ('Файл прочитан, но восстановление геометрии не завершено из-за ограничения '
           'обработки сложного листа. Исходник сохранён.')
WARNING = 'Исходник сохранён. После обновления обработки можно создать новую версию из этого документа.'


def public_failure_code(error, *, fallback='processing_failed'):
    code = getattr(error, 'code', None)
    return code if isinstance(code,str) and code in PUBLIC_CODES else fallback


class SourcePathsIncomplete(ValueError):
    code = CODE

    def __init__(self, diagnostic):
        super().__init__('Incomplete source paths') # Legacy failure wording only for compatibility.
        self.diagnostic = copy.deepcopy(diagnostic)


@contextmanager
def source_diagnostics(request, folder):
    """Use only inside a dedicated single-job child process.

    Capture structured graph counters at the producer, before legacy adapters
    reduce the exception to text. Never classify arbitrary exception messages.
    No graph limits/geometry are changed in this diagnostics-only candidate.
    """
    from . import simplification_qa_v1 as source
    original = source.graph_paths
    evidence = []

    def observed(skeleton):
        paths, stats = original(skeleton)
        if stats.get('search_incomplete'):
            reason = stats.get('reason')
            if reason is None:
                reason = 'source_path_budget' if len(paths) == 4096 else 'source_graph_incomplete'
            counters = {k:int(stats[k]) for k in ('pixels','pixel_edges','traced_edges','paths',
                'junction_pixels','isolated_pixels') if type(stats.get(k)) is int}
            value = dict(schema_version='cv-source-failure/1.0', code=CODE,
                stage='source_graph', reason=reason, counters=counters,
                input_sha256=request['input_sha256'], identity=request['_worker_identity'],
                intake_succeeded=True, conversion_completed=False)
            evidence.append(value)
            atomic_json(Path(folder)/'cv-source-failure.json',value)
            raise SourcePathsIncomplete(value)
        return paths,stats

    with patch.object(source,'graph_paths',observed):
        try:
            yield
        except Exception as error:
            # Preserve time/memory/integrity errors even if an earlier CV
            # fallback was recorded. Only the explicit legacy CV code upgrades.
            if getattr(error,'code',None) == CODE and evidence:
                raise SourcePathsIncomplete(evidence[-1]) from error
            raise


def upgrade_javascript(source):
    """Versioned UI transform; fail closed if upstream anchors change."""
    anchor = 'const errorLabels = {'
    if source.count(anchor) != 1:
        raise ValueError('Unexpected error-label contract')
    import json
    source = source.replace(anchor,anchor+' '+CODE+': '+json.dumps(MESSAGE,ensure_ascii=False)+',',1)
    old = "warning.textContent = status === 'failed' ? 'Исходник сохранён. Можно создать новую версию или загрузить другой файл.'"
    if source.count(old) != 1:
        raise ValueError('Unexpected failed-warning contract')
    source = source.replace(old,"warning.textContent = status === 'failed' ? (r?.error?.code === '"+CODE+
        "' ? "+json.dumps(WARNING,ensure_ascii=False)+" : 'Исходник сохранён. Можно создать новую версию или загрузить другой файл.')",1)
    return source


def install_api(api, repo):
    """Enrich only an explicitly stored new CV failure; never rewrite history."""
    from uuid import UUID
    from fastapi import Path as ApiPath
    from starlette.concurrency import run_in_threadpool
    from .worker_contract_v1 import identity_for_run
    route='/v1/jobs/{job_id}/versions/{version}/worker-error'
    previous=[r for r in api.router.routes if getattr(r,'path',None)==route]
    if len(previous)!=1:
        raise ValueError('Exactly one previous diagnostics route required')
    old=previous[0]
    api.router.routes.remove(old)

    @api.get(route)
    async def worker_error(job_id:UUID,version:int=ApiPath(ge=1)):
        document,_=await run_in_threadpool(repo.job,job_id)
        run=await run_in_threadpool(repo.run,job_id,version)
        if (str(document['id'])!=str(job_id) or str(run['job_id'])!=str(job_id)
                or run['version']!=version):
            raise ValueError('Foreign diagnostics identity')
        error=run.get('error')
        if run['status']=='failed' and isinstance(error,dict) and error.get('code')==CODE:
            identity=identity_for_run({**run,'owner':run.get('owner') or str(UUID(int=0))})
            return dict(available=True,request_id=identity.request_id,job_id=identity.job_id,
                version=version,proposal_id=None,page_index=None,code=CODE,recovered=False)
        # Existing failed runs retain processing_failed; no private-directory
        # search or reinterpretation of arbitrary old errors occurs.
        return await old.endpoint(job_id=job_id,version=version)
    return api


def create_web_app(settings, **dependencies):
    import inspect
    from fastapi.responses import Response
    from fastapi.routing import APIRoute
    from .service_profiles_v25 import api as base
    values=base.values_for(settings,dependencies)
    web=base.create_web_app(settings,**values)
    install_api(next(r.app for r in web.routes if getattr(r,'path',None)==''),values['queue'])
    path='/demo/assets/app.js'
    old=next(r for r in web.routes if getattr(r,'path',None)==path)
    async def javascript():
        response=old.endpoint()
        if inspect.isawaitable(response):response=await response
        return Response(upgrade_javascript(response.body.decode('utf-8')),
            media_type='text/javascript',headers={'Cache-Control':'no-store'})
    web.router.routes.remove(old)
    web.router.routes.insert(0,APIRoute(path,javascript,methods=['GET']))
    return web
