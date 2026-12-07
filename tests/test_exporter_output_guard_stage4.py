import os
from pathlib import Path

import ezdxf
from PIL import Image
import pytest

from cad_recovery import exporter
from cad_recovery.cli import main
from cad_recovery.intake import read_input
from test_exporter import graph_with_geometry
from output_guard_race import run as race

FOLDER=Path(__file__).resolve().parents[1]


def test_loads_this_checkout_exporter():
    assert Path(exporter.__file__).resolve()==FOLDER/'src/cad_recovery/exporter.py'


def test_real_intake_basename_source_in_subdirectory_is_not_overwritten(tmp_path):
    source=tmp_path/'input/sub/scan.png';source.parent.mkdir(parents=True)
    Image.new('RGB',(16,16),'white').save(source);before=source.read_bytes()
    graph,=read_input(source,tmp_path/'intake');assert graph.source.path==source.name
    graph_before=graph.model_dump(mode='json')
    result=exporter.export_dxf(graph,source)
    assert result['status']=='failed' and not result['audit']['readable']
    assert source.read_bytes()==before and graph.model_dump(mode='json')==graph_before


def test_existing_result_is_retained_before_building_document(tmp_path,monkeypatch):
    out=tmp_path/'result.dxf';out.write_bytes(b'previous result')
    def forbidden(*args,**kwargs):raise AssertionError('Do not build over an existing destination')
    monkeypatch.setattr(ezdxf,'new',forbidden)
    result=exporter.export_dxf(graph_with_geometry(),out)
    assert result['status']=='failed' and out.read_bytes()==b'previous result'


def test_destination_created_after_preflight_is_not_truncated(tmp_path,monkeypatch):
    out=tmp_path/'result.dxf';original_new=ezdxf.new
    def competing_new(*args,**kwargs):
        doc=original_new(*args,**kwargs);out.write_bytes(b'concurrent owner');return doc
    monkeypatch.setattr(ezdxf,'new',competing_new)
    result=exporter.export_dxf(graph_with_geometry(),out)
    assert result['status']=='failed' and not result['audit']['readable']
    assert out.read_bytes()==b'concurrent owner'


def test_two_actual_processes_only_one_can_publish_after_both_preflight_checks(tmp_path):
    result=race(tmp_path/'race',candidate=True)
    assert result['both_passed_preflight'] and len(result['successful_workers'])==1
    winner=result['successful_workers'][0]
    assert result['final_line_end']==[10.+winner,0.,0.]
    loser=result['workers'][1-winner]['report']
    assert loser['status']=='failed' and 'FileExistsError' in loser['errors'][-1]['message']


def test_hardlink_alias_preserves_both_names_and_contents(tmp_path):
    source=tmp_path/'original.png';source.write_bytes(b'synthetic source')
    alias=tmp_path/'alias.dxf';os.link(source,alias)
    graph=graph_with_geometry();graph.source.path=source.name
    result=exporter.export_dxf(graph,alias)
    assert result['status']=='failed' and source.samefile(alias)
    assert source.read_bytes()==alias.read_bytes()==b'synthetic source'


@pytest.mark.parametrize('dangling',[False,True])
def test_symlink_alias_is_retained_even_when_dangling(tmp_path,dangling):
    source=tmp_path/'original.png'
    if not dangling:source.write_bytes(b'synthetic source')
    alias=tmp_path/'alias.dxf'
    try:alias.symlink_to(source)
    except OSError as exc:pytest.skip('Filesystem does not permit symlink creation: '+str(exc))
    graph=graph_with_geometry();graph.source.path=source.name
    result=exporter.export_dxf(graph,alias)
    assert result['status']=='failed' and alias.is_symlink()
    if dangling:assert not source.exists()
    else:assert source.read_bytes()==b'synthetic source'


def test_nested_new_output_preserves_geometry_and_utf8(tmp_path):
    graph=graph_with_geometry();before=graph.model_dump(mode='json')
    out=tmp_path/'new/sub/result.dxf';result=exporter.export_dxf(graph,out)
    # This fixture deliberately has no accepted dimensions, just as baseline.
    assert result['status']=='needs_review' and graph.model_dump(mode='json')==before
    saved=ezdxf.readfile(out)
    assert saved.dxfversion=='AC1021' and result['audit']['errors']==result['audit']['fixes']==[]
    assert saved.modelspace().query('TEXT').first.dxf.text==graph.texts[0].raw
    assert dict(result['counts']['modelspace_by_type'])=={'LINE':1,'CIRCLE':1,'ARC':1,'LWPOLYLINE':1,'TEXT':1}


def test_failed_new_write_retains_partial_for_diagnosis_and_refuses_retry(tmp_path,monkeypatch):
    out=tmp_path/'result.dxf';original_new=ezdxf.new
    def broken_new(*args,**kwargs):
        doc=original_new(*args,**kwargs)
        def broken_write(stream):stream.write('partial synthetic result');raise OSError('synthetic disk failure')
        doc.write=broken_write
        return doc
    monkeypatch.setattr(ezdxf,'new',broken_new)
    first=exporter.export_dxf(graph_with_geometry(),out)
    assert first['status']=='failed' and out.read_text(encoding='utf-8')=='partial synthetic result'
    second=exporter.export_dxf(graph_with_geometry(),out)
    assert second['status']=='failed' and out.read_text(encoding='utf-8')=='partial synthetic result'


def test_cli_refuses_existing_sidecar_without_creating_dxf(tmp_path):
    source=tmp_path/'graph.json';source.write_text(graph_with_geometry().model_dump_json(),encoding='utf-8')
    out=tmp_path/'result.dxf';sidecar=out.with_suffix('.report.json');sidecar.write_bytes(b'previous report')
    assert main(['export-graph',str(source),'--output',str(out)])==1
    assert not out.exists() and sidecar.read_bytes()==b'previous report'
