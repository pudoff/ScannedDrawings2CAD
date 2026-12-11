from pathlib import Path
from copy import deepcopy
from dataclasses import replace
import importlib.util,sys
import numpy as np,pytest
import cad_recovery
from cad_recovery.grid_role_revision_v1 import sha
from cad_recovery.part_admission_v1 import object_sha
PATH=Path(__file__).resolve().parents[1]/'src/cad_recovery/nested_source_text_claims_v1.py'
name='cad_recovery.nested_source_text_claims_v1';spec=importlib.util.spec_from_file_location(name,PATH)
module=importlib.util.module_from_spec(spec);sys.modules[name]=module;setattr(cad_recovery,'nested_source_text_claims_v1',module);spec.loader.exec_module(module)


def row(ident,raw,box):
 l,t,r,b=box
 return dict(id=ident,raw=raw,polygon_px=[[l,t],[r,t],[r,b],[l,b]],confidence=.8,status='automatic_draft')


def scene(*,suffix=False,control=True):
 gray=np.full((40,80),255,np.uint8)
 for x in [10,18,26,34]:gray[10:14,x:x+2]=0
 if control:gray[10:14,55:57]=0
 roles=np.full_like(gray,255);roles[gray==0]=6
 packet=dict(gray=gray,roles=roles,geometry=[],summary=dict(size_px=[80,40],input_to_working=[[1,0,0],[0,1,0],[0,0,1]]))
 lines=[row('long','ABCD',[8,8,38,16]),row('fragment','CD' if suffix else 'ABC',[27,8,38,16] if suffix else [8,8,26,16])]
 if control:lines.append(row('unrelated','Z',[52,8,60,16]))
 ann=dict(lines=lines,dimensions=[],heads=[],chains=[],binding=dict(source_pixel_sha256=sha(gray)))
 owner=np.zeros_like(gray,np.uint16)
 meta=dict(source_sha256=sha(gray),size_px=[80,40],coordinate_system='working_raster_pixel_centres_y_up',input_to_export=[[1,0,0],[0,-1,39],[0,0,1]],objects=[])
 return packet,ann,owner,meta


def refresh(data):
 data[1]['binding']['source_pixel_sha256']=sha(data[0]['gray']);data[3]['source_sha256']=sha(data[0]['gray'])
 return data


def call(data,**kw):
 packet,ann,owner,meta=data
 return module.analyze(packet,ann,owner,meta,expected_context_sha256=module.context_sha(packet,ann,owner,meta),**kw)


@pytest.mark.parametrize('suffix',[False,True])
def test_strict_source_terminal_prefix_suffix_releases_only_duplicate_claim(suffix):
 data=scene(suffix=suffix);before=deepcopy(data)
 r=call(data)
 assert r['qualified_parent_ids']==['long'] and r['qualified_suppressed_claim_ids']==['fragment']
 assert len(r['source_bank_observations'])==3 and r['source_bank_observations']==data[1]['lines']
 old={x['id']:x for x in r['before_plan']};new={x['id']:x for x in r['proposed_after_plan']}
 assert not old['long']['visible'] and new['long']['visible']
 assert old['unrelated']==new['unrelated'] and new['unrelated']['visible']
 assert r['groups'][0]['relations'][0]['literal_relation']==('suffix' if suffix else 'prefix')
 assert np.array_equal(data[0]['gray'],before[0]['gray']) and np.array_equal(data[0]['roles'],before[0]['roles'])
 assert data[1]==before[1] and np.array_equal(data[2],before[2]) and data[3]==before[3]
 assert r['old_visible_readings_preserved'] and not r['CAD_patch_authorized'] and not r['native_source_literal_verified']


@pytest.mark.parametrize('raw',['XYZ','ABС','ABC ','abc'])
def test_literal_prefix_is_codepoint_exact_no_homoglyph_space_case_normalization(raw):
 data=scene();data[1]['lines'][1]['raw']=raw
 assert not call(data)['qualified_parent_ids']


def test_middle_fragment_is_not_a_terminal_crop():
 data=scene();data[1]['lines'][1]=row('fragment','BC',[19,8,28,16])
 assert not call(data)['qualified_parent_ids']


def test_fully_observed_shorter_word_is_not_discarded_by_length():
 data=scene();data[1]['lines'][1]=row('fragment','AB',[8,8,22,16])
 assert not call(data)['qualified_parent_ids']


def test_partial_component_inside_prefix_not_at_terminal_is_not_suppressed():
 data=scene();gray=data[0]['gray'];gray[9:15,18:20]=0;data[0]['roles'][gray==0]=6
 data[1]['lines'][1]=row('fragment','ABC',[8,10,28,14]);refresh(data)
 assert not call(data)['qualified_parent_ids']


def test_unqualified_full_competing_reading_holds_whole_group():
 data=scene();data[1]['lines'].append(row('other_complete','WXYZ',[8,8,38,16]))
 r=call(data);assert not r['qualified_parent_ids']
 assert 'foreign_or_unqualified_full_component_claim' in r['groups'][0]['reasons']


def test_two_complete_parents_never_choose_longest_or_confidence():
 data=scene();alternative=row('alternative','ABCDE',[8,8,38,16]);alternative['confidence']=.99
 data[1]['lines'].append(alternative)
 r=call(data);assert not r['qualified_parent_ids']
 assert all('fragment_has_multiple_complete_parents' in g['reasons'] for g in r['groups'])


def test_parent_with_nontext_role_is_not_overridden_by_zero_geometry_owner():
 data=scene();data[0]['roles'][10:14,18:20]=1
 r=call(data);assert not r['qualified_parent_ids'] and not r['qualified_suppressed_claim_ids']


def test_parent_with_partial_component_cannot_dominate_fragment():
 data=scene();data[1]['lines'][0]=row('long','ABCD',[8,8,34,16])
 assert not call(data)['qualified_parent_ids']


def test_parent_with_actual_geometry_ownership_is_protected():
 data=scene();data[2][10,10]=1;data[3]['objects']=[dict(replaced_ink_pixels=1)]
 assert not call(data)['qualified_parent_ids']


def test_reversed_fragment_baseline_is_not_equivalent():
 data=scene();r=data[1]['lines'][1];r['polygon_px']=[r['polygon_px'][i] for i in [1,0,3,2]]
 assert not call(data)['qualified_parent_ids']


def test_fragment_with_foreign_whole_component_is_not_contained():
 data=scene();data[0]['gray'][5:7,14:16]=0;data[0]['roles'][5:7,14:16]=6
 data[1]['lines'][1]['polygon_px']=[[8,4],[26,8],[26,16],[8,16]];refresh(data)
 assert not call(data)['qualified_parent_ids']


def test_multiline_parent_requires_a_different_contract():
 data=scene();data[1]['lines'][0]['raw']='ABCD\nEF'
 assert not call(data)['qualified_parent_ids']


def test_observation_order_does_not_choose_a_different_parent():
 data=scene();normal=call(data);data[1]['lines'].reverse();reverse=call(data)
 assert normal['qualified_parent_ids']==reverse['qualified_parent_ids']==['long']
 assert normal['qualified_suppressed_claim_ids']==reverse['qualified_suppressed_claim_ids']


@pytest.mark.parametrize('which',['gray','roles','annotations','ownership','metadata','geometry'])
def test_complete_current_context_rejects_stale_inputs(which):
 data=scene();p,a,o,m=data;expected=module.context_sha(p,a,o,m)
 if which=='gray':p['gray'][30,30]=0
 if which=='roles':p['roles'][10,10]=1
 if which=='annotations':a['lines'][0]['confidence']=.9
 if which=='ownership':o[30,30]=1
 if which=='metadata':m['units']='fake'
 if which=='geometry':p['geometry'].append(dict(id='fake'))
 with pytest.raises(ValueError,match='context stale'):
  module.analyze(p,a,o,m,expected_context_sha256=expected)


@pytest.mark.parametrize('limit',[module.Limits(pairs=0),module.Limits(groups=0)])
def test_work_caps_do_not_release_any_qualified_prefix(limit):
 with pytest.raises(module.Incomplete):call(scene(),limits=limit)


def test_cancel_is_explicit_no_candidate_prefix():
 with pytest.raises(module.Incomplete):call(scene(),cancelled=lambda:True)


def test_metadata_cannot_lie_about_indexed_geometry_pixel_counts():
 data=scene();data[2][10,10]=1;data[3]['objects']=[dict(replaced_ink_pixels=0)]
 with pytest.raises(ValueError,match='counts differ'):call(data)


def test_foreign_source_pixel_binding_is_not_a_text_authority():
 data=scene();data[3]['source_sha256']='bad'
 with pytest.raises(ValueError,match='pixel binding'):call(data)


def test_dimension_consumed_parent_is_never_reclassified_as_visible_text():
 data=scene();p,a,owner,meta=data
 p['geometry']=[dict(id='anchor',source_observation_id='observed-anchor',source_index_interval=[0,1],support_points=[[10,10],[34,10]])]
 a['dimensions']=[dict(id='dimension',kind='linear',evidence_mode='user_reviewed_draft',reviewer='synthetic-control',
   points_px=[[10,10],[34,10]],placement_px=[22,20],source_candidate_ids=[],anchor_source_candidate_ids=['anchor'],head_ids=[],ocr_line_ids=['long'])]
 r=call(data);assert not r['qualified_parent_ids']
 assert next(x for x in r['before_plan'] if x['id']=='long')['consumed_by_dimension']
