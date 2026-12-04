"""The retained C12 UI/API/child plus a fenced parent publication queue."""
from .publication_queue_v1 import Queue
from .publication_runtime_v1 import resolve
from .service_web_c12_v1 import api as previous
from .service_web_c12_v1.worker import process_once as original_process


def _install(api,runtime):
    @api.get('/v1/service-runtime')
    def service_runtime():
        return dict(version='35.0',runtime_sha256=runtime['sha256'],
                    profile_sha256=runtime['base_profile_sha256'],policy=runtime['policy'],
                    numerical_algorithms_changed=False)
    return api


def create_api(settings,**dependencies):
    runtime=resolve();dependencies.setdefault('queue',Queue(settings))
    return _install(previous.create_api(settings,**dependencies),runtime)


def create_web_app(settings,**dependencies):
    runtime=resolve();dependencies.setdefault('queue',Queue(settings))
    web=previous.create_web_app(settings,**dependencies)
    _install(next(r.app for r in web.routes if getattr(r,'path',None)==''),runtime)
    return web


def process_once(settings,queue=None,storage=None,*,runner=None):
    return original_process(settings,queue=queue or Queue(settings),storage=storage,runner=runner)
