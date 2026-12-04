"""CAD editor HTTP routes shared by the native and container Web applications."""
from contextlib import asynccontextmanager
import inspect
import io
import json
from pathlib import Path
import re
from typing import Literal
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZipFile

from ezdxf import DXFError
from fastapi import HTTPException, Query, Request
from fastapi.responses import Response
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool

from . import cad_editor_geometry_v1 as geometry
from . import cad_editor_learning_v1 as learning
from .cad_editor_store_v1 import EditorStore, SCHEMA, digest, revision_dxf, source_context, verified
from .service_profiles_v10.storage import Storage
from .service_profiles_v21.queue import Queue

ASSETS = Path(__file__).with_name('cad_editor_assets_v1')
BASE = '/v1/jobs/{job_id}/versions/{version}/pages/{page}/cad-editor'
NO_CACHE = {'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff'}
BODY_LIMIT = 8 * 1024**2


def check_assets():
    return {name: (ASSETS/name).read_text(encoding='utf-8')
            for name in ('cad-editor.js', 'cad-editor-shapes.js', 'cad-editor-canvas.js',
                         'cad-editor.css', 'cad-editor.html')}


def install(api, settings, dependencies):
    queue = dependencies.get('queue') or Queue(settings)
    files = dependencies.get('storage') or Storage(settings)
    store = EditorStore(queue)
    prior = api.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        async with prior(app):
            await run_in_threadpool(store.initialize)
            yield

    api.router.lifespan_context = lifespan

    def access(request):
        if not settings.token and (request.client is None or request.client.host not in ('127.0.0.1', '::1')):
            raise HTTPException(403, 'Откройте редактор с компьютера, на котором запущен сервис, или войдите по ключу.')

    def context_for(job, version, page):
        try:
            return source_context(queue, files, job, version, page)
        except OverflowError as error:
            raise HTTPException(413, str(error)) from error

    def get_drawing(db, context, revision=None):
        key = (context['job_id'], context['version'], context['page'])
        if revision:
            row = store.revision(db, *key, revision, full=True)
            if row['metadata']['context']['manifest_sha'] != context['manifest_sha']:
                raise HTTPException(409, 'Исходный манифест версии изменился.')
            return revision_dxf(row)
        return verified(files, context['original_dxf'], limit=geometry.DXF_LIMIT)

    def load(db, context, revision):
        try:
            return geometry.read_dxf(get_drawing(db, context, revision))
        except OverflowError as error:
            raise HTTPException(413, str(error)) from error
        except (DXFError, UnicodeError) as error:
            raise HTTPException(422, 'Формат DXF не поддерживается редактором.') from error

    @api.get(BASE)
    def drawing(request: Request, job_id: UUID, version: int, page: int):
        access(request)
        bound = context_for(job_id, version, page)
        with queue.connect() as db:
            latest = store.latest(db, job_id, version, page)
            revision = latest['id'] if latest else None
            doc = load(db, bound, revision)
            model = store.model(db)
        try:
            content = geometry.describe(doc)
        except OverflowError as error:
            raise HTTPException(413, str(error)) from error
        confirmed = learning.confirmations(doc, latest['metadata']) if latest else {}
        for entity in content['entities']:
            entity['role_eligible'] = entity['type'] in learning.CURVES
            entity['role_confirmed'] = entity['id'] in confirmed
        return response_json(dict(content, revision_id=str(revision) if revision else None,
                                  shared=bool(latest and latest['metadata']['shared']), has_suggestions=model is not None,
                                  role_layers=learning.ROLES,
                                  role_types=sorted(learning.CURVES),
                                  role_raster_mode=learning.feature_raster(bound)['mode'],
                                  manifest_sha=bound['manifest_sha'], base_dxf_sha=bound['original_dxf']['sha256'],
                                  render_box=bound['render_box'], dxf_to_source=bound['dxf_to_source'],
                                  raster_size=bound['raster_size'], source_id=bound['raster']['id']))

    def publish(payload, job, version, page):
        bound = context_for(job, version, page)
        ops = payload['operations']
        request_key = digest(json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False).encode())
        with queue.connect() as db:
            store.lock_page(db, job, version, page)
            try:
                recorded = store.revision(db, job, version, page, payload['id'])
            except KeyError:
                recorded = None
            if recorded:
                if recorded['request_sha'] != request_key:
                    raise HTTPException(409, 'Этот ключ сохранения уже использован для другой правки.')
                return published(recorded['id'], recorded['metadata'])
            latest = store.latest(db, job, version, page)
            previous = str(latest['id']) if latest else None
            if (bound['manifest_sha'] != payload['manifest_sha'] or bound['original_dxf']['sha256'] != payload['base_dxf_sha']
                    or previous != payload['parent']):
                raise HTTPException(409, 'Появилась новая ревизия. Сохраните нужные значения и откройте лист заново.')
            before = get_drawing(db, bound, previous)
            old = latest['metadata'] if latest else {}
            touched = set(old.get('touched', []))
            role_touched = set(old.get('role_touched', []))
            try:
                document = geometry.read_dxf(before)
                confirmed = learning.confirmations(document, old)
                explicit = set()
                if ops:
                    result, changes, removed, roles = geometry.apply(document, ops)
                    touched.difference_update(removed)
                    touched.update(changes)
                    explicit.update(roles)
                    document = geometry.read_dxf(result)
                    geometry.describe(document)
                else:
                    result = before
                confirmed = learning.confirmations(document, dict(role_confirmations=confirmed))
                for handle, fingerprint in learning.confirmations(
                        document, dict(reviewed=payload['reviewed'], role_touched=explicit)).items():
                    confirmed[handle] = fingerprint
                role_touched = (role_touched | explicit) & confirmed.keys()
            except OverflowError as error:
                raise HTTPException(413, str(error)) from error
            except (ValueError, TypeError, DXFError, AttributeError, KeyError, ArithmeticError) as error:
                message = str(error) if type(error) is ValueError and str(error) else 'Проверьте геометрию и поля объектов.'
                raise HTTPException(422, message) from error
            metadata = dict(schema_version='cad-editor-revision/1.0', context=bound, parent=previous,
                            corrected_sha=digest(result), previous_sha=digest(before), touched=sorted(touched),
                            operations=ops, role_touched=sorted(role_touched), role_confirmations=confirmed, shared=True,
                            reviewed=payload['reviewed'])
            store.create(db, job, version, page, payload['id'], request_key, metadata, result)
            return published(payload['id'], metadata)

    async def operation_payload(request, *, saving):
        access(request)
        if request.headers.get('content-type', '').split(';')[0] != 'application/json':
            raise HTTPException(415, 'Ожидается JSON с правками.')
        origin = request.headers.get('origin')
        if origin and origin != str(request.base_url).rstrip('/'):
            raise HTTPException(403, 'Сохранение доступно со страницы сервиса.')
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > BODY_LIMIT:
                raise HTTPException(413, 'Слишком много правок для одного сохранения.')
            body.extend(chunk)
        try:
            payload = json.loads(body)
            required = {'parent', 'manifest_sha', 'base_dxf_sha', 'operations'}
            if saving:
                required |= {'id', 'reviewed'}
            if not isinstance(payload, dict) or set(payload) - ({'share'} if saving else set()) != required:
                raise ValueError()
            if saving:
                payload['id'] = str(UUID(payload['id']))
            if payload['parent'] is not None:
                payload['parent'] = str(UUID(payload['parent']))
            if not isinstance(payload['operations'], list) or len(payload['operations']) > 12000:
                raise ValueError()
            if saving and (type(payload.get('share', True)) is not bool or type(payload['reviewed']) is not bool):
                raise ValueError()
            json.dumps(payload, allow_nan=False)
        except (ValueError, AttributeError, TypeError, RecursionError) as error:
            raise HTTPException(422, 'Некорректный запрос сохранения.') from error
        return payload

    def render_preview(payload, job_id, version, page):
        context = context_for(job_id, version, page)
        with queue.connect() as db:
            latest = store.latest(db, job_id, version, page)
            parent = str(latest['id']) if latest else None
            if parent != payload['parent']:
                raise HTTPException(409, 'Лист уже изменён. Откройте редактор заново.')
            if (context['manifest_sha'] != payload['manifest_sha'] or
                    context['original_dxf']['sha256'] != payload['base_dxf_sha']):
                raise HTTPException(409, 'Исходный результат изменён. Откройте редактор заново.')
            doc = load(db, context, parent)
        try:
            entities = geometry.preview_operations(doc, payload['operations'])
        except OverflowError as error:
            raise HTTPException(413, str(error)) from error
        except (ValueError, KeyError, TypeError, DXFError, AttributeError, ArithmeticError) as error:
            raise HTTPException(422, 'Не удалось построить предпросмотр: ' + str(error)) from error
        return dict(parent=parent, entities=entities)

    @api.post(BASE+'/preview')
    async def preview(request: Request, job_id: UUID, version: int, page: int):
        payload = await operation_payload(request, saving=False)
        return response_json(await run_in_threadpool(render_preview, payload, job_id, version, page))

    @api.put(BASE)
    async def commit(request: Request, job_id: UUID, version: int, page: int):
        payload = await operation_payload(request, saving=True)
        result = await run_in_threadpool(publish, payload, job_id, version, page)
        return response_json(result)

    @api.get(BASE+'/{revision}/download')
    def download(request: Request, job_id: UUID, version: int, page: int, revision: UUID,
                 format: Literal['dxf', 'windows', 'zip'] = 'dxf'):
        access(request)
        with queue.connect() as db:
            row = store.revision(db, job_id, version, page, revision, full=True)
        data = revision_dxf(row)
        filename = f'page-{page+1:03d}-edited'
        try:
            if format == 'zip':
                data, fonts = geometry.dxf_with_bundled_fonts(data)
                stream = io.BytesIO()
                with ZipFile(stream, 'w', ZIP_DEFLATED) as bundle:
                    bundle.writestr(filename + '.dxf', data)
                    for name in (*fonts, 'DejaVu-LICENSE.txt', 'README.txt'):
                        bundle.writestr(name, (ASSETS / name).read_bytes())
                data = stream.getvalue()
                return attachment(data, 'application/zip', filename + '.zip',
                                  {'X-Content-SHA256': digest(data)})
            if format == 'windows':
                data = geometry.windows_dxf(data)
        except OverflowError as error:
            raise HTTPException(413, str(error)) from error
        return attachment(data, 'application/dxf', filename + '.dxf',
                          {'X-Content-SHA256': digest(data)})

    @api.get(BASE+'/{revision}/training-pair')
    def training_pair(request: Request, job_id: UUID, version: int, page: int, revision: UUID):
        access(request)
        with queue.connect() as db:
            row = store.revision(db, job_id, version, page, revision, full=True)
            meta = row['metadata']
            if not meta['shared']:
                raise KeyError(revision)
            context = meta['context']
            group = learning.pair_group(db, context['group'])
            lineage, parent = [], meta['parent']
            while parent is not None:
                item = store.revision(db, job_id, version, page, parent)
                ancestor = item['metadata']
                lineage.append(dict(id=parent, corrected_sha=ancestor['corrected_sha'], operations=ancestor['operations']))
                parent = ancestor['parent']
        raster = verified(files, context['raster'], limit=50*1024**2)
        base = verified(files, context['original_dxf'], limit=geometry.DXF_LIMIT)
        target = revision_dxf(row)
        public_context = {**context, **{key: {k: v for k, v in context[key].items() if k != 'path'}
                                      for key in ('raster', 'original_dxf')}}
        feature_raster = learning.feature_raster(context)
        feature_ref = feature_raster['reference']
        feature_source = (verified(files, feature_ref, limit=50*1024**2)
                          if feature_ref['sha256'] != context['raster']['sha256'] else None)
        public_context['feature_raster'] = {**feature_raster, 'reference': {
            **{k: v for k, v in feature_ref.items() if k != 'path'},
            'filename': 'source-native.png' if feature_source is not None else 'source.png'}}
        manifest = dict(meta, context=public_context, revision_id=str(revision), group=group, split=learning.split(group),
                        lineage=list(reversed(lineage)), schema_version='cad-feedback-pair/1.0')
        stream = io.BytesIO()
        with ZipFile(stream, 'w', ZIP_DEFLATED) as bundle:
            bundle.writestr('source.png', raster)
            if feature_source is not None:
                bundle.writestr('source-native.png', feature_source)
            bundle.writestr('original.dxf', base)
            bundle.writestr('corrected.dxf', target)
            bundle.writestr('pair.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode())
        return attachment(stream.getvalue(), 'application/zip', f'cad-feedback-{revision}.zip')

    @api.get(BASE+'/suggestions')
    def role_suggestions(request: Request, job_id: UUID, version: int, page: int):
        access(request)
        bound = context_for(job_id, version, page)
        with queue.connect() as db:
            model = store.model(db)
            if model is None:
                return response_json(dict(revision_id=None, suggestions=[]))
            latest = store.latest(db, job_id, version, page)
            revision = latest['id'] if latest else None
            doc = load(db, bound, revision)
        revision_id = str(revision) if revision else None
        try:
            suggestions = learning.suggestions(doc, bound, model, files)
        except learning.RasterUnavailable as error:
            return response_json(dict(revision_id=revision_id, suggestions=[], status='raster_unavailable',
                                      detail=str(error)))
        return response_json(dict(revision_id=revision_id, suggestions=suggestions, status='available'))

    @api.get('/v1/cad-editor/training')
    def status(request: Request):
        access(request)
        with queue.connect() as db:
            progress = learning.training_progress(db)
            row = db.execute(f"SELECT sequence, created_at, report - 'candidate' - 'predictions' - 'consumed_groups' AS report "
                             f'FROM {SCHEMA}.training_runs ORDER BY sequence DESC LIMIT 1').fetchone()
            model = store.model(db)
        if row:
            row['created_at'] = row['created_at'].isoformat()
            row['download_url'] = f"/v1/cad-editor/training/runs/{row['sequence']}"
        return response_json(dict(progress, latest=row, suggestions_enabled=model is not None))

    @api.get('/v1/cad-editor/training/runs/{sequence}')
    def training_run(request: Request, sequence: int):
        access(request)
        with queue.connect() as db:
            row = db.execute(f'SELECT created_at, pairs, report FROM {SCHEMA}.training_runs WHERE sequence=%s',
                             (sequence,)).fetchone()
        if row is None:
            raise HTTPException(404, 'Прогон обучения не найден.')
        row['created_at'] = row['created_at'].isoformat()
        return attachment(json.dumps(row, ensure_ascii=False, allow_nan=False).encode(),
                          'application/json', f'cad-training-{sequence}.json')

    @api.get('/v1/cad-editor/training/pairs')
    def catalog(request: Request, after: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)):
        access(request)
        with queue.connect() as db:
            rows = db.execute('SELECT * FROM (' + learning.FEEDBACK_QUERY +
                              ') AS pairs WHERE sequence>%s ORDER BY sequence LIMIT %s', (after, limit+1)).fetchall()
            groups = learning.canonical_groups(db.execute(learning.GROUP_QUERY))
        pairs = []
        for row in rows[:limit]:
            ctx = row['metadata']['context']
            group = groups[ctx['group']]
            pairs.append(dict(id=str(row['id']), job_id=ctx['job_id'], version=ctx['version'], page=ctx['page'],
                              group=group, split=learning.split(group), format=ctx['format'], dpi=ctx['dpi'],
                              url=published(row['id'], row['metadata'])['training_pair_url']))
        return response_json(dict(pairs=pairs, next_after=rows[limit-1]['sequence'] if len(rows) > limit else None))

    return api


def response_json(content):
    return Response(json.dumps(content, ensure_ascii=False, allow_nan=False),
                    media_type='application/json; charset=utf-8', headers=NO_CACHE)


def published(revision, meta):
    bound = meta['context']
    route = BASE.format(job_id=bound['job_id'], version=bound['version'], page=bound['page'])
    return dict(revision_id=str(revision), corrected_sha=meta['corrected_sha'], shared=meta['shared'],
                download_url=f'{route}/{revision}/download',
                training_pair_url=f'{route}/{revision}/training-pair' if meta['shared'] else None)


def attachment(data, media_type, filename, headers=None):
    return Response(data, media_type=media_type, headers={
        **NO_CACHE, **(headers or {}), 'Content-Disposition': f'attachment; filename="{filename}"'})


def transform_javascript(source):
    # The final Web module keeps pageArtifact tied to the current job and version.
    source = "import {createCadEditor} from './cad-editor.js';\n" + source
    anchor = '  const inspector = createInspector('
    if source.count(anchor) != 1:
        raise ValueError('CAD editor entrypoint changed')
    source = source.replace(anchor, '''  const cadEditor = createCadEditor({request, current: () => ({
    jobId: state.jobId, version: state.version, page: state.page, ready: !!pageArtifact('dxf')
  })});
''' + anchor, 1)
    for hook in ('  function renderPage() {', '  function renderState() {'):
        if source.count(hook) != 1:
            raise ValueError('CAD editor page context hook changed')
        source = source.replace(hook, hook + '\n    cadEditor.refresh();', 1)
    return source.replace("if(path.includes('/corrections'))", "if(path.includes('/corrections')||path.includes('/cad-editor'))")


def transform_html(body, markup):
    hint = 'Для новой сборки выберите «CAD · целые объекты и рамка». Результат можно просмотреть и скачать в DXF.'
    if body.count(hint) != 1:
        raise ValueError('CAD editor profile hint changed')
    body = body.replace(hint, 'Профиль по умолчанию распознаёт геометрию, текст и рамку. '
                        'После обработки сравните DXF со сканом и при необходимости исправьте лист.')
    help_steps = (
        '<li><strong>Загрузите чертёж</strong><p>Выберите PNG, JPEG или PDF до 50 МБ. '
        'PDF может содержать до 20 страниц. Профиль по умолчанию создаёт DXF для каждого листа.</p></li>'
        '<li><strong>Проверьте результат</strong><p>Выберите лист, сравните DXF со сканом '
        'и проверьте геометрию, надписи, размеры и масштаб.</p></li>'
        '<li><strong>Исправьте чертёж</strong><p>Откройте «Редактировать чертёж». '
        'Выбранный объект подсвечивается синим. Перетаскивайте опоры или меняйте координаты, '
        'текст и оформление в панели свойств. Shift добавляет объекты к выбору.</p></li>'
        '<li><strong>Сохраните и скачайте DXF</strong><p>Кнопка «Готово и скачать» сохраняет '
        'ревизию листа и добавляет скан и оба DXF в локальный набор для обучения. '
        'Отметьте «Весь лист проверен», если проверили роли линий на всём листе.</p></li>'
    )
    body, count = re.subn(r'(<ol class="help-steps">).*?(</ol>)',
                          lambda match: match[1] + help_steps + match[2], body, flags=re.S)
    if count != 1:
        raise ValueError('CAD editor help changed')
    body = body.replace('</head>', '<link rel="stylesheet" href="/demo/assets/cad-editor.css"></head>', 1)
    return body.replace('</body>', markup + '\n</body>', 1)


def install_web(web):
    sources = check_assets()
    markup = sources.pop('cad-editor.html')
    sources[geometry.TEXT_FONT] = (ASSETS / geometry.TEXT_FONT).read_bytes()
    media_types = {'.css': 'text/css', '.js': 'text/javascript', '.ttf': 'font/ttf'}
    for file, body in sources.items():
        def endpoint(file, body):
            def asset():
                return Response(body, media_type=media_types[Path(file).suffix], headers=NO_CACHE)
            return asset
        web.router.routes.insert(0, APIRoute('/demo/assets/'+file, endpoint(file, body), methods=['GET']))

    path = '/demo/assets/app.js'
    old = next(r for r in web.router.routes if getattr(r, 'path', None) == path)

    async def javascript():
        response = old.endpoint()
        if inspect.isawaitable(response):
            response = await response
        return Response(transform_javascript(response.body.decode('utf-8')), media_type='text/javascript', headers=NO_CACHE)

    web.router.routes[web.router.routes.index(old)] = APIRoute(path, javascript, methods=['GET'])
    index = next(r for r in web.router.routes if getattr(r, 'path', None) == '/')

    async def html():
        response = index.endpoint()
        if inspect.isawaitable(response):
            response = await response
        body = transform_html(response.body.decode('utf-8'), markup)
        headers = {k: v for k, v in response.headers.items() if k.lower() not in ('content-length', 'content-type')}
        return Response(body, media_type='text/html', headers=headers)

    web.router.routes[web.router.routes.index(index)] = APIRoute('/', html, methods=['GET'])
    return web
