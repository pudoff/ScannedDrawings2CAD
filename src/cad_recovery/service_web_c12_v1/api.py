"""V33 UI/API plus an explicit C12 profile and streamed 512-MiB PDF uploads."""
from dataclasses import replace
from uuid import UUID
import hmac
import inspect
from fastapi import Request,HTTPException,Query
from fastapi.responses import Response,JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from cad_recovery.profile_evidence_bridge_v1 import install as install_legacy
install_legacy()
from cad_recovery.service_profiles_v25 import api as previous
from cad_recovery.service_profiles_v15.api import dependencies_for
from cad_recovery.profile_contract_v9 import DEFINITIONS,NATIVE
from cad_recovery.web_c12_profile_v1 import NAME,PDF_LIMIT,ProcessingOptions,resolve_profile
from cad_recovery.web_c12_upload_v1 import Storage,upload_limit
from cad_recovery.web_c12_assets_v1 import html,javascript
from .queue import Queue


def values_for(settings,dependencies):
    values=dict(dependencies)
    values.setdefault('queue',Queue(settings));values.setdefault('storage',Storage(settings))
    return dependencies_for(settings,values)


def add_routes(api,settings,values):
    repo,files=values['queue'],values['storage']
    old_upload=next(r for r in api.routes if getattr(r,'path',None)=='/v1/jobs' and 'POST' in getattr(r,'methods',[]))
    replaced={('/v1/jobs','POST'),('/v1/jobs/{job_id}/versions','POST'),('/v1/profiles','GET')}
    api.router.routes=[r for r in api.routes if not any((getattr(r,'path',None),m) in replaced for m in getattr(r,'methods',[]))]

    @api.middleware('http')
    async def scoped_header_limit(request,call_next):
        if settings.token and not hmac.compare_digest(request.headers.get('authorization','').encode(),('Bearer '+settings.token).encode()):
            return await call_next(request) # Retained authentication supplies the same 401.
        if request.method=='POST' and request.url.path=='/v1/jobs':
            limit=(upload_limit(request.query_params.get('filename',''),settings.max_upload_bytes)
                if request.query_params.get('profile')==NAME else settings.max_upload_bytes)
            raw=request.headers.get('content-length')
            if raw is not None:
                try:length=int(raw)
                except ValueError:return JSONResponse({'detail':'Invalid Content-Length'},status_code=400)
                if length<0:return JSONResponse({'detail':'Invalid Content-Length'},status_code=400)
                if length>limit:return JSONResponse({'detail':'Request body limit exceeded for selected profile'},status_code=413)
        return await call_next(request)

    @api.get('/v1/profiles')
    def profiles():
        return dict(schema_version='processing-profile-list/web-c12/1.0',default=NATIVE,
            profiles=[resolve_profile(n) for n in DEFINITIONS]+[resolve_profile(NAME)])

    @api.post('/v1/jobs',status_code=202)
    async def upload(request:Request,filename:str=Query(min_length=1,max_length=180),profile:str=NATIVE,
                     render_dpi:float=120.,image_dpi:float|None=None,rotation_deg:int=0):
        if profile!=NAME:
            return await old_upload.endpoint(request,filename,profile,render_dpi,image_dpi,rotation_deg)
        try:options=ProcessingOptions(profile=profile,render_dpi=render_dpi,image_dpi=image_dpi,rotation_deg=rotation_deg)
        except ValidationError:raise HTTPException(422,'Invalid processing options')
        if request.headers.get('content-type','').split(';')[0] not in ('application/pdf','image/png','image/jpeg','application/octet-stream'):
            raise HTTPException(415,'Send a PDF/PNG/JPEG raw body')
        await run_in_threadpool(resolve_profile,NAME)
        try:record=await files.upload_experimental(filename,request.stream())
        except OverflowError:raise HTTPException(413,'Upload limit exceeded for selected profile')
        row=await run_in_threadpool(repo.create,record,options.model_dump())
        return dict(job_id=record['id'],version=row['version'],status=row['status'],status_url=f"/v1/jobs/{record['id']}")

    @api.post('/v1/jobs/{job_id}/versions',status_code=202)
    async def version(request:Request,job_id:UUID):
        body=bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body)>4096:raise HTTPException(413,'Options limit exceeded')
        try:options=ProcessingOptions.model_validate_json(bytes(body) or b'{}')
        except ValidationError:raise HTTPException(422,'Invalid processing options')
        row=await run_in_threadpool(repo.new_version,job_id,options.model_dump())
        return dict(job_id=str(job_id),version=row['version'],status=row['status'])
    return api


def create_api(settings,**dependencies):
    values=values_for(settings,dependencies)
    api=previous.create_api(replace(settings,max_upload_bytes=PDF_LIMIT),**values)
    return add_routes(api,settings,values)


def create_web_app(settings,**dependencies):
    values=values_for(settings,dependencies)
    web=previous.create_web_app(replace(settings,max_upload_bytes=PDF_LIMIT),**values)
    add_routes(next(r.app for r in web.routes if getattr(r,'path',None)==''),settings,values)
    for path,transform,media in [('/',html,'text/html'),('/demo/assets/app.js',javascript,'text/javascript')]:
        old=next(r for r in web.routes if getattr(r,'path',None)==path)
        def endpoint(old=old,transform=transform,media=media):
            async def amended():
                response=old.endpoint()
                if inspect.isawaitable(response):response=await response
                return Response(transform(response.body.decode('utf8')),media_type=media,
                    headers={k:v for k,v in response.headers.items() if k.lower() not in ('content-length','content-type')})
            return amended
        web.router.routes=[r for r in web.routes if r is not old]
        web.router.routes.insert(0,APIRoute(path,endpoint(),methods=['GET']))
    return web
