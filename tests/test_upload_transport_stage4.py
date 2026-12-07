"""Bind the actual legacy upload dependency, not just its advertised list."""
from io import BytesIO
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from cad_recovery.service_profiles_v11 import api as advertised_api
from cad_recovery.service_profiles_v10 import api as upload_api
from cad_recovery.service_profiles_v2.config import Settings
from cad_recovery.service_profiles_v9.storage import Storage


def test_legacy_upload_keeps_bytes_when_actual_profile_dependency_is_bound(tmp_path,monkeypatch):
    settings=Settings(tmp_path/'storage','postgresql://unused');files=Storage(settings);saved=[]
    class Queue:
        def ping(self):return True
        def create(self,record,options):saved.append((record,options));return dict(version=1,status='queued')
    stub=lambda name:dict(name=name,schema_version='processing-profile/6.0')
    # V11 upgrades the list; its upload closure belongs to V10. The historical
    # failing test patches only V11 and unintentionally resolves a real binding.
    monkeypatch.setattr(advertised_api,'resolve_profile',stub)
    monkeypatch.setattr(upload_api,'resolve_profile',stub)
    web=advertised_api.create_web_app(settings,queue=Queue(),storage=files,
        reviews=SimpleNamespace(),correction_store=SimpleNamespace())
    buffer=BytesIO();Image.new('RGB',(4,4)).save(buffer,format='PNG');body=buffer.getvalue()
    with TestClient(web) as client:
        assert client.get('/').status_code==200
        response=client.post('/v1/jobs?filename=small.png&profile=native_cad_layers_draft',
            content=body,headers={'content-type':'image/png'})
        assert response.status_code==202,response.text
        assert client.get('/v1/input-capabilities').json()['policy']['max_pixels']==600_000_000
    assert len(saved)==1 and files.path(saved[0][0]['input_path']).read_bytes()==body
    assert saved[0][1]['profile']=='native_cad_layers_draft'
