"""Additional-profile isolation and coherent public compact proof."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import ezdxf
import pytest
from cad_recovery import unified_pipeline_v3 as pipeline
from cad_recovery.unified_service_profile_v1 import ProcessingOptions, NAME, COMPACT_NAME


def test_additional_profile_does_not_change_default_or_accept_historical_names():
    assert ProcessingOptions().profile==NAME
    assert ProcessingOptions(profile=COMPACT_NAME).profile==COMPACT_NAME
    with pytest.raises(ValueError):ProcessingOptions(profile='native_cad_c12_experimental')


@pytest.fixture
def compact(tmp_path,monkeypatch):
    base=tmp_path/'base';base.mkdir();output=tmp_path/'output'
    doc=ezdxf.new('R2010');doc.layers.new('UNRESOLVED_INK');doc.layers.new('SOURCE_INK')
    for l,t,r,b in [(2,2,8,3),(2,3,3,8),(7,3,8,8),(2,7,8,8)]:
        doc.modelspace().add_solid([(l-.5,30-.5-b),(r-.5,30-.5-b),(l-.5,30-.5-t),(r-.5,30-.5-t)],dxfattribs={'layer':'UNRESOLVED_INK'})
    doc.modelspace().add_text('R10',dxfattribs={'insert':(4,12),'height':2})
    doc.saveas(base/'page.dxf')
    (base/'ann.json').write_text('{}');(base/'ocr.json').write_text('{"text":"R10"}')
    page=dict(page_index=0,status='ok',artifacts=dict(dxf='page.dxf',dxf_preview='preview.png',demo_export='demo.json',native_annotations='ann.json'),demo_export=dict(working_size_px=[40,30]))
    (base/'demo.json').write_text(json.dumps(page['demo_export']));shutil.copytree(base,output)
    monkeypatch.setattr(pipeline,'render_review_dxf',lambda path,target:target.write_bytes(b'actual renderer covered separately'))
    report=dict(source_sha256='a'*64,pages=[page]);binding=dict(sha256='b'*64,numerical_base_profile_sha256='c'*64)
    proof=pipeline._compact(base,output,report,binding)
    pipeline.write_json(output/'proof.json',proof)
    report['compact_residual_integration']=dict(equivalence=dict(path='proof.json',sha256=pipeline.digest(output/'proof.json')),pages=proof['pages'])
    monkeypatch.setattr(pipeline,'validate_c12_public',lambda *args:True)
    return SimpleNamespace(base=base,output=output,report=report,binding=binding,proof=proof)


def test_public_summary_stays_equal_after_equivalence_adds_payload_hashes(compact):
    c=compact;page=c.report['pages'][0]
    assert page['demo_export']==pipeline.read(c.output/'demo.json')
    assert c.proof['pages'][0]['output_residual_HATCH']==1
    assert pipeline.validate_public(c.output,c.report,c.binding)
    assert (c.output/'ocr.json').read_bytes()==(c.base/'ocr.json').read_bytes()


@pytest.mark.parametrize('which',['ocr.json','page.dxf','private/compact-residual/page-001/diagnostic-original.dxf','private/compact-residual/page-001/receipt.json'])
def test_compact_proof_rejects_late_source_archive_CAD_or_OCR_changes(compact,which):
    c=compact;p=c.output/which;p.write_bytes(p.read_bytes()+b'\n')
    with pytest.raises(ValueError):pipeline.validate_public(c.output,c.report,c.binding)
