"""Boundary contact is a pixel-cell proof, never permission to erase a cut glyph."""
import cv2
import numpy as np
import pytest
from cad_recovery.digital_text_ruling_v1 import Budget
from cad_recovery.quantized_text_boundary_v1 import boundary_margin


def scene():
    labels = np.zeros((90, 180), np.int32)
    labels[60:62, :] = 1
    polygon = np.array([[20, 15], [150, 17], [149, 60], [19, 58]], float)
    return labels, polygon


@pytest.mark.parametrize('vertical', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_only_half_pixel_boundary_cells_with_independent_straight_ruling(vertical, reverse):
    labels, polygon = scene()
    if vertical: labels = labels.T.copy(); polygon = polygon[:, ::-1].copy()
    if reverse: polygon = polygon[[1, 0, 3, 2]]
    before = labels.copy(); result = boundary_margin(labels, 1, polygon, Budget())
    assert result is not None
    assert result['strict_interior_pixel_centres'] == 0
    assert 0 < result['maximum_contact_cell_area_fraction'] <= .5+1e-9
    assert result['independent_digital_ruling']['source_cells_exact']
    assert result['rational_halfplane_tests'] and not result['partial_component_pixels_consumed']
    assert np.array_equal(before, labels)


def test_strictly_interior_pixel_centre_refuses_even_very_small_overlap():
    labels, polygon = scene(); polygon[2:, 1] += .01
    assert boundary_margin(labels, 1, polygon, Budget()) is None


def test_no_contact_is_not_a_proposal():
    labels, polygon = scene(); polygon[:, 1] -= 2
    assert boundary_margin(labels, 1, polygon, Budget()) is None


@pytest.mark.parametrize('defect', ['curve', 'gap', 'hole', 'glyph'])
def test_boundary_contact_alone_cannot_replace_the_ruling_proof(defect):
    labels, polygon = scene()
    if defect == 'curve':
        labels[:] = 0
        for x in range(labels.shape[1]):
            low = 60+int((x-120)**2*.002)
            labels[low:low+2, x] = 1
    elif defect == 'gap': labels[:, 100:104] = 0
    elif defect == 'hole': labels[60, 110] = 0
    else:
        labels[:] = 0
        cv2.ellipse(labels, (135, 67), (10, 7), 0, 0, 360, 1, 2)
    assert boundary_margin(labels, 1, polygon, Budget()) is None


def test_longitudinal_contact_does_not_authorize_contact_at_short_end():
    labels, polygon = scene()
    labels[:] = 0; labels[:, 150:152] = 1
    assert boundary_margin(labels, 1, polygon, Budget()) is None


def test_exact_policy_budget_cannot_be_bypassed():
    labels, polygon = scene()
    with pytest.raises(ValueError):
        boundary_margin(labels, 1, polygon, Budget(maximum_samples=0))
