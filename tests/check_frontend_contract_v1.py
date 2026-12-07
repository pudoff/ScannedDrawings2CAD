"""Actual generated assets and ASGI routes; isolated in-memory dependencies, no DB/model."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
parser.add_argument('--runtime',type=Path,required=True);parser.add_argument('--controls',action='store_true')
args=parser.parse_args();ROOT=args.source.resolve();RUNTIME=args.runtime.resolve()
sys.path[:0]=[str(ROOT/'src'),*[str(RUNTIME/p) for p in ('runtime/algorithm-deps','artifacts/service-runtime-v1/deps','artifacts/cv-skeleton-runtime-v1/deps')]]
from fastapi.testclient import TestClient
from cad_recovery import cad_editor_api_v1 as editor,web_tables_api_v3 as legacy
from cad_recovery.service_v1.config import Settings
from cad_recovery.service_unified_v1 import api
from cad_recovery.web_c12_upload_v1 import Storage

def require(value,message):
    if not value:raise ValueError(message)
def sha(raw):return hashlib.sha256(raw).hexdigest()

def main():
    require(Path(api.__file__).resolve()==ROOT/'src/cad_recovery/service_unified_v1/api.py','Wrong actual source root')
    original=legacy.app_js();sources=api.check_assets();cases=[]
    with tempfile.TemporaryDirectory() as temporary:
        settings=Settings(Path(temporary)/'storage','postgresql://not-used',token='isolated-QA')
        queue=SimpleNamespace(bind_storage=lambda:None,ping=lambda:True,connect=lambda:nullcontext(None))
        store=SimpleNamespace(initialize=lambda:None,latest=lambda *a:None,model=lambda *a:None)
        deps=dict(queue=queue,storage=Storage(settings),reviews=SimpleNamespace(list=lambda *a:[]),correction_store=object(),table_store=object())
        with patch.object(editor,'EditorStore',lambda repo:store):
            app=api.create_web_app(settings,**deps)
            with TestClient(app,headers={'Authorization':'Bearer isolated-QA'}) as client:
                app_response=client.get('/demo/assets/app.js');table_response=client.get('/demo/assets/tables.js')
                require(app_response.status_code==200 and table_response.status_code==200,'Actual asset route failed')
                require(app_response.content==sources['app.js'].encode() and table_response.content==sources['tables.js'].encode(),'HTTP/check_assets bytes differ')
                cases.append('actual_HTTP_and_check_assets_byte_equal')
                class LegacyTableCalled(RuntimeError):pass
                def forbidden():raise LegacyTableCalled('Old tables producer must not run')
                with patch.object(legacy,'tables_js',forbidden):
                    require(client.get('/demo/assets/tables.js').content==table_response.content,'Current table route called legacy producer')
                    require(api.check_assets()['tables.js'].encode()==table_response.content,'Current table preflight called legacy producer')
                cases.append('legacy_tables_producer_not_selected_HTTP_or_preflight')
                if args.controls:
                    from cad_recovery.frontend_asset_contract_v1 import validate_app_template,AssetTemplateError,APP_MARKERS
                    require(validate_app_template(original) is original,'Valid template was rewritten')
                    def rejected(operation):
                        try:operation()
                        except AssetTemplateError:return
                        raise ValueError('Malformed producer output was accepted')
                    for bad in (None,b'not text',17):rejected(lambda bad=bad:validate_app_template(bad))
                    cases.append('wrong_input_types_rejected')
                    for name,marker in APP_MARKERS:
                        for fault,bad in [('missing',original.replace(marker,'')),('duplicate',original+'\n'+marker)]:
                            rejected(lambda bad=bad:validate_app_template(bad))
                            with patch.object(legacy,'app_js',lambda bad=bad:bad):
                                rejected(api.check_assets)
                                rejected(lambda:client.get('/demo/assets/app.js'))
                            cases.append(name+'_'+fault+'_pure_preflight_HTTP_rejected')
                    require(client.get('/demo/assets/app.js').content==app_response.content,'Negative controls changed subsequent valid output')
                    cases.append('valid_output_preserved_after_negative_controls')
    print(json.dumps(dict(status='FRONTEND_EXPLICIT_CONTRACT_CONTROLS_PASS' if args.controls else 'FRONTEND_BASELINE_BYTES_CAPTURED',
        optimization=sys.flags.optimize,source_root=str(ROOT),actual_app_sha256=sha(sources['app.js'].encode()),
        actual_tables_sha256=sha(sources['tables.js'].encode()),asset_sha256={k:sha(v.encode() if isinstance(v,str) else v) for k,v in sources.items()},
        cases=cases,models_or_DB_or_conversions=0)))

if __name__=='__main__':main()
