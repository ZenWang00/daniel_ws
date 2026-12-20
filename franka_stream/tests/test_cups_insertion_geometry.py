"""RGB-D tube estimates use one measured frame; no models or hardware."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cups.insertion_geometry import estimate_tube_geometry


def fixture():
    shape = (160, 100)
    depth = np.full(shape, .5, dtype=np.float32)
    intrinsic = np.array([[1000., 0., 50.], [0., 1000., 80.], [0., 0., 1.]])
    mask = np.zeros(shape, dtype=bool)
    mask[15:145, 42:61] = True
    pixels = [(80, 50), (30, 43), (130, 43), (20, 43), (140, 43)]
    points = np.array([[(c-50)*.0005, (r-80)*.0005, .5] for r, c in pixels])
    sample = dict(frame=dict(frame_id=7, captured_at=4.2, arrays=dict(
        depth=depth, intrinsic=intrinsic, T_base_camera=np.eye(4))),
        raw_points=points.copy(), points=points.copy(), masks=np.stack([mask]*len(points)))
    roles = dict(tube=dict(mask_id=12, grasp_keypoint_id=0, axis_from_keypoint_id=1,
                          axis_toward_tip_keypoint_id=2, top_keypoint_id=3, tip_keypoint_id=4))
    return sample, roles, [0, 1, 2, 3, 4]


def test_visible_ends_provide_length_and_surface_reference_not_half_radius():
    sample, roles, ids = fixture()
    result = estimate_tube_geometry(sample, roles, ids)
    assert result['tube_length_m'] == pytest.approx(.06)
    assert result['endpoints_visible']
    assert result['axis_source'] == 'observed_physical_endpoint_chord'
    # The selected chord lies near the observed side, not the inferred centre.
    assert result['radial_distance_p95_m'] > .007
    assert result['tube_radius_m'] == pytest.approx(result['radial_distance_p95_m'] + .002)
    assert result['radius_upper_estimate_m'] == result['tube_radius_m']
    assert not result['radius_is_certified_upper_bound']
    assert not result['axis_is_verified_centerline']
    assert not result['physical_dimensions_verified']
    assert result['frame_id'] == 7 and result['captured_at'] == 4.2
    assert result['valid_depth_pixels'] == 130*19


def test_raw_points_take_precedence_over_smoothed_history():
    sample, roles, ids = fixture()
    sample['points'][:] = 999.
    result = estimate_tube_geometry(sample, roles, ids)
    assert result['tube_length_m'] == pytest.approx(.06)
    assert result['keypoint_observation_source'] == 'raw_points'


@pytest.mark.parametrize('missing', ['both_null', 'tip_occluded', 'top_occluded'])
def test_missing_endpoints_never_turn_shaft_anchor_span_into_total_length(missing):
    sample, roles, ids = fixture()
    if missing == 'both_null':
        roles['tube'].update(tip_keypoint_id=None, top_keypoint_id=None)
    else:
        sample['raw_points'][4 if missing == 'tip_occluded' else 3] = np.nan
    result = estimate_tube_geometry(sample, roles, ids)
    assert result['tube_length_m'] is None
    assert not result['endpoints_visible']
    assert result['length_source'] == 'unobserved'
    assert result['axis_source'] == 'observed_shaft_anchor_line'
    assert result['axis_keypoint_ids'] == [2, 1]


def test_background_is_excluded_and_calibrated_rigid_frame_does_not_change_dimensions():
    sample, roles, ids = fixture()
    reference = estimate_tube_geometry(sample, roles, ids)
    sample['frame']['arrays']['depth'][~sample['masks'][0]] = 4.
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler('xyz', [.7, -.2, .3]).as_matrix()
    transform[:3, 3] = [.2, -.4, .1]
    sample['frame']['arrays']['T_base_camera'] = transform
    sample['raw_points'] = sample['raw_points'] @ transform[:3, :3].T + transform[:3, 3]
    result = estimate_tube_geometry(sample, roles, ids)
    assert result['tube_radius_m'] == pytest.approx(reference['tube_radius_m'])
    assert result['tube_length_m'] == pytest.approx(reference['tube_length_m'])
    np.testing.assert_allclose(result['axis_reference_base_m'], sample['raw_points'][[4, 3]])


def test_insufficient_or_nonfinite_depth_cannot_supply_geometry():
    sample, roles, ids = fixture()
    sample['frame']['arrays']['depth'][:] = np.nan
    sample['frame']['arrays']['depth'][20:25, 45:50] = .5
    with pytest.raises(ValueError, match='50 valid'):
        estimate_tube_geometry(sample, roles, ids)


def test_small_partial_patch_is_rejected_despite_many_pixels():
    sample, roles, ids = fixture()
    sample['masks'][:, :75] = False
    sample['masks'][:, 85:] = False
    with pytest.raises(ValueError, match='shaft extent'):
        estimate_tube_geometry(sample, roles, ids)


def test_excessive_radius_is_rejected_not_clamped_to_allowed_limit():
    sample, roles, ids = fixture()
    sample['raw_points'][:, 0] += .1
    with pytest.raises(ValueError, match='outside 1'):
        estimate_tube_geometry(sample, roles, ids)


def test_unknown_role_id_or_changed_order_is_rejected():
    sample, roles, ids = fixture()
    roles['tube']['top_keypoint_id'] = 999
    with pytest.raises(ValueError, match='absent'):
        estimate_tube_geometry(sample, roles, ids)
    sample, roles, ids = fixture()
    sample['ids'] = list(reversed(ids))
    with pytest.raises(ValueError, match='do not match'):
        estimate_tube_geometry(sample, roles, ids)


def test_missing_both_endpoints_and_one_axis_anchor_does_not_invent_axis():
    sample, roles, ids = fixture()
    roles['tube'].update(tip_keypoint_id=None, top_keypoint_id=None)
    sample['raw_points'][1] = np.nan
    with pytest.raises(ValueError, match='two visible'):
        estimate_tube_geometry(sample, roles, ids)


def test_bad_mask_frame_or_axis_geometry_is_rejected():
    sample, roles, ids = fixture()
    for change, message in (
        (lambda value: value.update(masks=np.ones((1, 160, 100), bool)), 'match all'),
        (lambda value: value['frame'].update(frame_id=True), 'named RGB-D'),
        (lambda value: value['raw_points'].__setitem__(4, value['raw_points'][3]), '4 cm'),
        (lambda value: value['frame']['arrays']['T_base_camera'].__setitem__((0, 0), -1.), 'transform'),
    ):
        invalid = deepcopy(sample)
        change(invalid)
        with pytest.raises(ValueError, match=message):
            estimate_tube_geometry(invalid, roles, ids)
