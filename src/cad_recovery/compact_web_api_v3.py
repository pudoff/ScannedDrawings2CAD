"""Compact demo policy with the Web V32 display-only DXF correction."""
from .compact_runtime_v1 import activate,binding
activate()
from .service_profiles_v25 import api as previous
from .clean_demo_policy_v1 import install,install_web,DEFAULT,EXCLUDED,SCHEMA
from . import cad_editor_api_v1 as cad_editor


def check_assets():
    from .service_profiles_v10.api import index_html
    from .clean_demo_policy_v1 import index_html as transform,javascript
    assets=previous.check_assets();assets['app.js']=javascript(assets['app.js'])
    html=transform(index_html())
    if 'value="'+DEFAULT+'" selected' not in html or 'value="'+EXCLUDED+'"' in html:
        raise ValueError('Clean demo default selector differs')
    assets['app.js']=cad_editor.transform_javascript(assets['app.js'])
    assets.update(cad_editor.check_assets())
    cad_editor.transform_html(html, assets['cad-editor.html'])
    return assets


def upgrade(api):
    install(api)
    @api.get('/v1/runtime')
    def runtime():
        return dict(binding(),reprocessing_excluded_profiles=[EXCLUDED],
            clean_demo_default_policy_accepted=True,default_profile=DEFAULT,submission_policy=SCHEMA,
            web_version='32',dxf_renderer_version='comparison-svg/2.0')
    return api


def create_api(settings,**dependencies):
    return cad_editor.install(upgrade(previous.create_api(settings,**dependencies)),settings,dependencies)


def create_web_app(settings,**dependencies):
    web=previous.create_web_app(settings,**dependencies)
    api=next(r.app for r in web.routes if getattr(r,'path',None)=='');upgrade(api)
    cad_editor.install(api,settings,dependencies)
    return cad_editor.install_web(install_web(web))
