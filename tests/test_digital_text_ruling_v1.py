"""Exact digital source strips, unchanged guards and no ownership shortcuts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import cv2
import pytest
from unittest.mock import patch
from cad_recovery import digital_text_ruling_v1 as adapter
from cad_recovery.digital_text_ruling_v1 import Budget,BudgetExceeded,digital_margin,margin_line
from cad_recovery import native_text_publication_v1 as old
from cad_recovery.grid_role_revision_v1 import sha


def strip(width=6,slope=0.,vertical=False,*,curve=False,gap=False,hole=False,double=False):
    height,length=220,360;x=np.arange(length)
    top=np.floor(145.25+slope*(x-180)+(0.0007*(x-180)**2 if curve else 0)).astype(int)
    labels=np.zeros((height,length),np.int32)
    for column,low in enumerate(top):
        labels[low:low+width,column]=1
        if double:labels[low+width+3:low+2*width+3,column]=1
    if gap:labels[:,175:180]=0
    if hole:labels[top[180]+width//2,180]=0
    u=np.array([1.,slope]);u/=np.linalg.norm(u);v=np.array([-u[1],u[0]])
    center=np.array([180.,148.+width/2]);left=center-100*u-75*v
    polygon=np.array([left,left+200*u,left+200*u+80*v,left+80*v])
    if vertical:return labels.T.copy(),polygon[:,::-1].copy()
    return labels,polygon


@pytest.mark.parametrize('width',[1,2,4,6,12])
@pytest.mark.parametrize('slope',[0.,.125,-.125,.5])
@pytest.mark.parametrize('vertical',[False,True])
def test_source_exact_rotated_finite_width_strips(width,slope,vertical):
    labels,polygon=strip(width,slope,vertical);before=labels.copy();budget=Budget()
    result=digital_margin(labels,1,polygon,budget)
    assert result is not None
    assert result['shared_slope'] and result['source_cells_exact'] and result['ruling_pixels_preserved']
    assert result['max_line_error_px']<=2 and result['p95_line_error_px']<=1.25
    assert budget.samples<=4_000_000 and np.array_equal(before,labels)


@pytest.mark.parametrize('kind',['curve','gap','hole','double'])
def test_curve_gap_hole_and_multiple_run_rejected(kind):
    labels,polygon=strip(**{kind:True})
    assert digital_margin(labels,1,polygon,Budget()) is None


def test_original_margin_and_extent_guards_reject_cropped_glyph():
    labels=np.zeros((220,360),np.int32)
    cv2.ellipse(labels,(180,110),(30,28),0,0,360,1,5)
    polygon=np.array([[125,130],[235,130],[235,208],[125,208]],float)
    assert digital_margin(labels,1,polygon,Budget()) is None


def test_center_intrusion_rejected():
    labels,polygon=strip();polygon[:,1]-=40
    assert digital_margin(labels,1,polygon,Budget()) is None


@pytest.mark.parametrize('vertical',[False,True])
def test_original_misplaced_fixture_stays_outside_twenty_percent_margin(vertical):
    labels,polygon=strip(width=12,slope=.125,vertical=vertical)
    unit=polygon[3]-polygon[0];unit/=np.linalg.norm(unit)
    polygon[2:]+=2*unit
    # Original82px fixture puts v_min=0.79816, outside required >=0.80.
    assert digital_margin(labels,1,polygon,Budget()) is None


def test_legacy_thin_proof_exact():
    labels,polygon=strip(width=1)
    baseline=old.margin_line(labels,1,polygon);assert baseline is not None
    budget=Budget();assert margin_line(labels,1,polygon,budget)==baseline
    assert budget.legacy_accepts==1 and budget.samples==0


def test_budget_refusal_before_read_and_shared_no_reset():
    labels,polygon=strip();probe=Budget();assert digital_margin(labels,1,polygon,probe)
    cost=probe.samples
    low=Budget(1)
    with pytest.raises(BudgetExceeded):digital_margin(labels,1,polygon,low)
    assert low.samples==0
    shared=Budget(cost)
    assert digital_margin(labels,1,polygon,shared)
    assert shared.samples==cost
    with pytest.raises(BudgetExceeded):digital_margin(labels,1,polygon,shared)
    assert shared.samples==cost


def test_cancel_policy_limit_and_counter_mutations():
    labels,polygon=strip();cancel=Budget(cancelled=lambda:True)
    with pytest.raises(InterruptedError):digital_margin(labels,1,polygon,cancel)
    assert cancel.samples==0
    for field,value in [('samples',-1),('limit',4_000_001)]:
        budget=Budget();setattr(budget,field,value)
        with pytest.raises(ValueError):digital_margin(labels,1,polygon,budget)
    budget=Budget()
    with patch.dict(old.POLICY,maximum_line_error_px=3):
        with pytest.raises(ValueError):digital_margin(labels,1,polygon,budget)


def source_plan(known=False,shared=False):
    labels,polygon=strip();gray=np.full(labels.shape,255,np.uint8);gray[labels>0]=0
    gray[95:120,130:145]=0;gray[95:120,170:185]=0
    roles=np.full(gray.shape,255,np.uint8)
    if known:roles[95:120,130:145]=1
    row=dict(id='line',raw='12',polygon_px=polygon.tolist())
    lines=[row,dict(row,id='other')] if shared else [row]
    return dict(gray=gray,roles=roles,geometry=[]),dict(lines=lines,dimensions=[],heads=[],chains=[],
        binding=dict(source_pixel_sha256=sha(gray)))


@pytest.mark.parametrize('known,shared',[(True,False),(False,True)])
def test_known_role_and_shared_source_stay_hidden(known,shared):
    packet,annotations=source_plan(known,shared)
    result=adapter.compile_annotations(packet,annotations)
    assert not any(row['visible'] for row in result['text'])
    assert result['publication_proof']['source_budget']['calls']==0


def test_annotation_plan_preserves_ruling_and_only_owns_full_glyphs():
    packet,annotations=source_plan();gray=packet['gray'].copy();roles=packet['roles'].copy()
    baseline=old.baseline(packet,annotations);assert not baseline['text'][0]['visible']
    result=adapter.compile_annotations(packet,annotations)
    assert result['text'][0]['visible']
    assert np.array_equal(gray,packet['gray']) and np.array_equal(roles,packet['roles'])
    assert np.array_equal(result['protection'],baseline['protection'])
    assert not result['replacement'][145:160].any()
    assert result['replacement'][95:120,130:145].all()
    assert result['replacement'][95:120,170:185].all()


def test_cancel_restores_alias_and_nested_scope_refused():
    packet,annotations=source_plan();original=old.margin_line
    with pytest.raises(InterruptedError):adapter.compile_annotations(packet,annotations,cancelled=lambda:True)
    assert old.margin_line is original and adapter._active is False
    with patch.object(adapter,'_active',True):
        with pytest.raises(RuntimeError,match='Dedicated serial'):adapter.compile_annotations(packet,annotations)
