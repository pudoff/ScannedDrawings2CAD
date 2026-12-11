"""Unified numerical profile, retained V33 viewer, immutable history and CAD editor.

No compact/runtime activation and no historical binding monkeypatching take place
here. The worker remains responsible for verifying and executing its runtime.
"""
from dataclasses import replace
import hmac
import inspect
from pathlib import Path
import re
from uuid import UUID

from fastapi import HTTPException, Path as ApiPath, Query, Request
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from cad_recovery import cad_editor_api_v1 as editor
from cad_recovery.cad_editor_service_geometry_v1 import install as install_editor_geometry
from cad_recovery.service_profiles_v25 import api as previous
from cad_recovery.service_profiles_v15.api import dependencies_for
from cad_recovery.unified_result_compat_v1 import load_result
from cad_recovery.unified_release_runtime_v1 import load_distribution
from cad_recovery.unified_service_profile_v1 import NAME, LABEL, NAMES, LABELS, ProcessingOptions, resolve_profile
from cad_recovery.web_c12_upload_v1 import Storage
from . import assets
from .comparison import install as install_comparison
from .queue import Queue

PDF_LIMIT = 512 * 1024**2
RASTER_LIMIT = 50 * 1024**2
EDITOR_PATH = re.compile(r'^/v1/jobs/[^/]+/versions/[0-9]+/pages/[0-9]+/cad-editor(?:/preview)?$')
NO_CACHE = {'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff'}
ROOT = Path(__file__).resolve().parents[3]


def values_for(settings, dependencies):
    values = dict(dependencies)
    if values.get('queue') is None:
        values['queue'] = Queue(settings)
    if values.get('storage') is None:
        values['storage'] = Storage(replace(settings, max_upload_bytes=RASTER_LIMIT))
    return dependencies_for(settings, values)


def _install_authentication(api, settings):
    # The retained local middleware has a 4-KiB POST cap, including editor
    # previews. Replace that exact instance, never its source or global binding.
    old = [item for item in api.user_middleware if
        getattr(item.kwargs.get('dispatch'), '__name__', None) == 'authentication' and
        getattr(item.kwargs.get('dispatch'), '__module__', None) == 'cad_recovery.service_demo_v1.api']
    if len(old) != 1 or api.middleware_stack is not None:
        raise ValueError('Retained authentication boundary changed')
    api.user_middleware.remove(old[0])

    @api.middleware('http')
    async def authentication(request, call_next):
        if settings.token and not hmac.compare_digest(
            request.headers.get('authorization', '').encode(), ('Bearer ' + settings.token).encode()):
            return JSONResponse({'detail': 'Authorization required'}, status_code=401)
        if request.method in ('POST', 'PUT', 'PATCH'):
            if re.fullmatch(r'/v1/jobs/[^/]+/versions/[0-9]+/pages/[0-9]+/(?:tables|corrections)(?:/.*)?', request.url.path):
                return JSONResponse({'detail': 'В этом режиме используйте «Редактировать чертёж». '
                    'Повторная обработка таблиц и прежние исправления требуют отдельного совместимого сервиса.'},
                    status_code=409)
            limit = 4096
            if request.method == 'POST' and request.url.path == '/v1/jobs':
                limit = PDF_LIMIT if request.query_params.get('filename', '').lower().endswith('.pdf') else RASTER_LIMIT
            elif EDITOR_PATH.fullmatch(request.url.path):
                limit = editor.BODY_LIMIT
            raw = request.headers.get('content-length')
            if raw is not None:
                try:
                    length = int(raw)
                except ValueError:
                    return JSONResponse({'detail': 'Invalid Content-Length'}, status_code=400)
                if length < 0:
                    return JSONResponse({'detail': 'Invalid Content-Length'}, status_code=400)
                if length > limit:
                    return JSONResponse({'detail': 'Request body limit exceeded'}, status_code=413)
        return await call_next(request)


def add_routes(api, settings, values):
    repo, files = values['queue'], values['storage']
    if getattr(api.state, 'unified_dependencies', None) is not None:
        raise ValueError('Unified API/editor already installed')
    api.state.unified_dependencies = values
    _install_authentication(api, settings)
    replaced = {('/v1/jobs', 'POST'), ('/v1/jobs/{job_id}/versions', 'POST'),
        ('/v1/profiles', 'GET'), ('/v1/jobs/{job_id}/versions/{version}/artifacts', 'GET')}
    api.router.routes = [route for route in api.routes if not any(
        (getattr(route, 'path', None), method) in replaced for method in getattr(route, 'methods', ()))]

    @api.get('/v1/profiles')
    def profiles():
        return dict(schema_version='processing-profile-list/unified/1.0', default=NAME,
                    profiles=[resolve_profile(name) for name in NAMES], labels=LABELS, historical_results_readable=True)

    @api.get('/v1/service-runtime')
    def service_runtime():
        distribution, _, contract = load_distribution(ROOT)
        if (contract['service']['version'] != 'V36'
                or not contract['service'].get('Web_connected')
                or contract['service']['integration_state'] not in ('M6_selected_C12','stage4_retained_C12_API_IO_guard')):
            raise ValueError('This API requires the installed V36 service contract')
        # Startup verifies installed file bytes. This read only revalidates the
        # small release catalogs and reports identity; it never rehashes models.
        return dict(schema_version='unified-service-status/1.0', service_version='V36',
            runtime_version=contract['runtime_version'], runtime_index_sha256=distribution['index_sha256'],
            numerical_profile_sha256=contract['numerical']['profile_sha256'],
            profile=NAME, profile_label=LABEL, service_wired=True, quality_admitted=False,
            manual_CAD_verified=False, capabilities=dict(
                historical_results_readable=True, historical_identity_preserved=True,
                editor_revisions=True, cancel_selected_processing=True, isolated_dxf_viewer=True,
                legacy_table_recompute=False, legacy_correction_recompute=False,
                raster_upload_limit_bytes=RASTER_LIMIT, pdf_upload_limit_bytes=PDF_LIMIT))

    @api.post('/v1/jobs', status_code=202)
    async def upload(request: Request, filename: str = Query(min_length=1, max_length=180),
                     profile: str = NAME, render_dpi: float = 120., image_dpi: float | None = None,
                     rotation_deg: int = 0):
        try:
            options = ProcessingOptions(profile=profile, render_dpi=render_dpi,
                                        image_dpi=image_dpi, rotation_deg=rotation_deg)
        except ValidationError as error:
            raise HTTPException(422, 'Invalid processing options') from error
        if request.headers.get('content-type', '').split(';')[0] not in (
            'application/pdf', 'image/png', 'image/jpeg', 'application/octet-stream'):
            raise HTTPException(415, 'Send a PDF, PNG or JPEG as the raw request body')
        await run_in_threadpool(resolve_profile, options.profile)
        try:
            record = await files.upload_experimental(filename, request.stream())
        except OverflowError as error:
            raise HTTPException(413, 'Upload limit exceeded') from error
        # A lost acknowledgement can follow COMMIT: do not delete the original.
        row = await run_in_threadpool(repo.create, record, options.model_dump())
        return dict(job_id=record['id'], version=row['version'], status=row['status'],
                    status_url=f"/v1/jobs/{record['id']}")

    @api.post('/v1/jobs/{job_id}/versions', status_code=202)
    async def version(request: Request, job_id: UUID):
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 4096:
                raise HTTPException(413, 'Options limit exceeded')
            body.extend(chunk)
        try:
            options = ProcessingOptions.model_validate_json(bytes(body) or b'{}')
        except ValidationError as error:
            raise HTTPException(422, 'Invalid processing options') from error
        row = await run_in_threadpool(repo.new_version, job_id, options.model_dump())
        return dict(job_id=str(job_id), version=row['version'], status=row['status'])

    def result(job_id, version):
        document, _ = repo.job(job_id)
        row = repo.run(job_id, version)
        if str(document['id']) != str(job_id) or str(row['job_id']) != str(job_id) or row['version'] != version:
            raise ValueError('Stored result context differs')
        return row, load_result(files, row, document=document, executable_profiles=[resolve_profile(name) for name in NAMES])

    @api.get('/v1/jobs/{job_id}/versions/{version}/result-info')
    def result_info(job_id: UUID, version: int = ApiPath(ge=1)):
        _, view = result(job_id, version)
        return {key: value for key, value in view.items() if key not in ('report', 'summary')}

    @api.get('/v1/jobs/{job_id}/versions/{version}/artifacts')
    def artifacts(job_id: UUID, version: int = ApiPath(ge=1)):
        row, view = result(job_id, version)
        _, manifest = files.manifest(row)
        return dict(job_id=job_id, version=version, quality=view['summary'],
            result_identity={key: value for key, value in view.items() if key not in ('report', 'summary')},
            artifacts=[{key: value for key, value in item.items() if key != 'path'} | {
                'download_url': f"/v1/jobs/{job_id}/versions/{version}/artifacts/{item['id']}"}
                for item in manifest['files']])

    @api.post('/v1/jobs/{job_id}/versions/{version}/cancel')
    async def cancel(request: Request, job_id: UUID, version: int = ApiPath(ge=1)):
        origin = request.headers.get('origin')
        if origin and origin != str(request.base_url).rstrip('/'):
            raise HTTPException(403, 'Same-origin request required')
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > 4096:
                raise HTTPException(413, 'Cancellation body limit exceeded')
        row = await run_in_threadpool(repo.cancel, job_id, version)
        return dict(job_id=str(job_id), version=row['version'], status=row['status'], error=row.get('error'))

    install_comparison(api, values)
    from cad_recovery.cv_failure_diagnostics_v1 import install_api
    install_api(api, repo)
    install_editor_geometry()
    editor.install(api, settings, values)
    return api


def create_api(settings, **dependencies):
    values = values_for(settings, dependencies)
    return add_routes(previous.create_api(settings, **values), settings, values)


def create_web_app(settings, **dependencies):
    values = values_for(settings, dependencies)
    web = previous.create_web_app(settings, **values)
    api = next(route.app for route in web.routes if getattr(route, 'path', None) == '')
    add_routes(api, settings, values)
    for path, transform, media in (('/', assets.html, 'text/html'),
                                 ('/demo/assets/app.js', assets.javascript, 'text/javascript')):
        old = next(route for route in web.routes if getattr(route, 'path', None) == path)

        def transformed(old=old, transform=transform, media=media):
            async def amended():
                response = old.endpoint()
                if inspect.isawaitable(response):
                    response = await response
                return Response(transform(response.body.decode('utf-8')), media_type=media,
                    headers={key: value for key, value in response.headers.items()
                             if key.lower() not in ('content-length', 'content-type')})
            return amended

        web.router.routes[web.router.routes.index(old)] = APIRoute(path, transformed(), methods=['GET'])
    for name, body in assets.editor_assets().items():
        def asset_endpoint(body, name):
            # No endpoint parameters: query strings must never replace asset bytes.
            def asset():
                return Response(body, media_type={'.css': 'text/css', '.js': 'text/javascript',
                                '.ttf': 'font/ttf'}[Path(name).suffix], headers=NO_CACHE)
            return asset
        web.router.routes.insert(0, APIRoute('/demo/assets/' + name, asset_endpoint(body, name), methods=['GET']))
    return web


def check_assets():
    from cad_recovery.service_profiles_v10.api import index_html
    sources = previous.check_assets()
    sources['app.js'] = assets.javascript(sources['app.js'])
    sources.update(assets.editor_assets())
    sources['index.html'] = assets.html(index_html())
    return sources
