"""Real-frame adapter regression for the original planned RGB-D control core."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cups.insertion import CONTROLLER, InsertionControl, build_scene


def observations(count=2, floors=True):
    ids = [0, 1, 2, 3, 4]
    points = [[.3, 0., .2], [.3, 0., .26], [.3, 0., .14], [.3, 0., .28], [.3, 0., .12]]
    cups = []
    for i in range(count):
        center = np.array([.5, -.15+.15*i, .08])
        keys = [5+5*i+j for j in range(4)]
        floor = 9+5*i
        ids.extend(keys+[floor])
        points.extend(center+[.04*np.cos(a), .04*np.sin(a), 0.] for a in np.arange(4)*np.pi/2)
        points.append(center-[0., 0., .08])
        cups.append(dict(object_name=f'cup_{i+1:02d}', mask_id=10+i,
                         mouth_keypoint_ids=keys, floor_keypoint_ids=[floor],
                         weight=(i+1)/(count*(count+1)/2)))
    roles = dict(tube=dict(mask_id=0, grasp_keypoint_id=0, axis_from_keypoint_id=1,
                          axis_toward_tip_keypoint_id=2, top_keypoint_id=3, tip_keypoint_id=4), cups=cups)
    pose = np.array([.3, 0., .2, 0., 0., 0., 1.])
    return roles, ids, np.array(points), pose


def fixture(count=2, floors=True):
    roles, ids, points, pose = observations(count, floors)
    scene = build_scene(roles, ids, points, pose, [1., 0., 0.], {})
    scene.update(frame_id=30, captured_at=10., paired_robot_received_at=10.)
    c = InsertionControl(scene, [0., -.7, .02], [.85, .7, .9], .14)
    return c, roles, ids, points, pose


def metadata(index, stamp=None, **changes):
    stamp = 10.+index*.02 if stamp is None else stamp
    return dict(frame_id=index, captured_at=stamp, control_time_s=stamp,
                paired_robot_received_at=stamp, **changes)


def sample(c, points, measured):
    out = points.copy()
    for key, local in c.scene['tube_in_ee_m'].items():
        out[int(key)] = Rotation.from_quat(measured[3:]).apply(local)+measured[:3]
    return out


def step(c, ids, points, pose, index, stick=(0., 0.)):
    return c.step(stick, .02, pose, ids=ids, points=sample(c, points, pose),
                  frame_metadata=metadata(index), paired_pose=pose)


def test_scene_uses_original_rgbd_controller_with_observed_endpoint_binding():
    c, roles, ids, points, pose = fixture()
    assert c.scene['controller'] == CONTROLLER
    assert c.core.__class__.__name__ == 'RGBDTulipControl'
    assert c.core.phase == 'transit'
    assert not c.core.start_from_support and not c.core.check_grasp
    assert c.core.require_observed_floor
    assert c.core.allow_frame_gaps
    np.testing.assert_allclose(c.core.prior, [1/3, 2/3])
    for key, local in c.scene['tube_in_ee_m'].items():
        np.testing.assert_allclose(pose[:3]+Rotation.from_quat(pose[3:]).apply(local), points[int(key)])
    assert c.scene['grasp_release_automatic'] is False


@pytest.mark.parametrize('count', [1, 2, 3, 5])
def test_generic_target_count_and_original_vlm_priors(count):
    c, roles, ids, points, pose = fixture(count)
    result = step(c, ids, points, pose, 31)
    assert len(result['confidence']) == count
    np.testing.assert_allclose(result['confidence'], [cup['weight'] for cup in roles['cups']])
    assert c.core.u is not None and result['gripper'] is None
    assert result['frame_consumed']


def test_packet_keeps_actual_frame_pairing_and_never_fakes_grip_or_contact_truth():
    c, roles, ids, points, pose = fixture()
    result = step(c, ids, points, pose, 41)
    packet = result['observation']
    assert packet['frame_index'] == 41
    assert packet['frame_time_s'] == packet['paired_robot_received_at'] == 10.82
    np.testing.assert_allclose(packet['paired_tcp_pose'], pose)
    flower = packet['flowers']['tube_01']
    assert 'co_motion_valid' not in flower and 'jaw_positions' not in packet
    assert not packet['physical_contacts_measured'] and not packet['grasp_identity_verified']
    assert flower['tip']['source'] == 'rgbd'
    assert flower['lowest']['source'] == 'rgbd_extent_estimate'
    assert flower['visible_extent_valid']
    assert packet['relative_depth']['cup_01']['geometry_pair_valid']


def test_core_attachment_uses_camera_paired_wrist_not_later_servo_sample():
    c, _, ids, points, paired_pose = fixture()
    current = paired_pose.copy(); current[0] += .003
    result = c.step([0, 0], .02, current, ids=ids, points=points,
                    frame_metadata=metadata(31), paired_pose=paired_pose)
    assert result['frame_consumed']
    expected = Rotation.from_quat(paired_pose[3:]).inv().apply(points[4]-paired_pose[:3])
    np.testing.assert_allclose(c.core._tip_in_tcp, expected)


def test_repeated_missing_and_out_of_order_frames_hold_without_advancing_core():
    c, _, ids, points, pose = fixture()
    result = step(c, ids, points, pose, 31, (1., 0.))
    pose = result['pose']
    before = c.pose.copy(), c.core.u.copy(), c.beliefs.copy(), c.core._last_frame
    for meta in (metadata(31), metadata(30), None):
        result = c.step([1., 0.], .02, pose, ids=ids, points=points,
                        frame_metadata=meta, paired_pose=pose)
        assert not result['frame_consumed']
        np.testing.assert_array_equal(c.pose, before[0])
        np.testing.assert_array_equal(c.core.u, before[1])
        np.testing.assert_array_equal(c.beliefs, before[2])
        assert c.core._last_frame == before[3]


@pytest.mark.parametrize('mutation', ['old', 'unpaired', 'no_time', 'wrong_ids'])
def test_invalid_frame_evidence_holds_instead_of_inventing_freshness(mutation):
    c, _, ids, points, pose = fixture()
    frame = metadata(31)
    if mutation == 'old': frame['control_time_s'] += .251
    if mutation == 'unpaired': frame['paired_robot_received_at'] += .051
    if mutation == 'no_time': frame.pop('captured_at')
    if mutation == 'wrong_ids': ids = ids[::-1]
    result = c.step([1, 0], .02, pose, points=points, ids=ids,
                    frame_metadata=frame, paired_pose=pose)
    assert not result['frame_consumed'] and result['warning']
    np.testing.assert_array_equal(result['pose'], pose)
    assert c.last_packet is None


def test_tube_occlusion_uses_original_explicit_manual_fk_not_fake_visual_points():
    c, _, ids, points, pose = fixture()
    step(c, ids, points, pose, 31)
    hidden = points.copy(); hidden[:5] = np.nan
    result = c.step([1., 0.], .02, pose, points=hidden, ids=ids,
                    frame_metadata=metadata(32), paired_pose=pose)
    assert result['guidance_source'] == 'manual_fk'
    assert result['geometry_cached'] and result['gripper'] is None
    assert result['observation']['flowers']['tube_01']['tip']['source'] == 'unknown'
    assert result['observation']['flowers']['tube_01']['top']['source'] == 'unknown'
    assert not np.array_equal(result['pose'], pose)


def test_nullable_endpoint_roles_use_same_observed_axis_bindings_in_scene_and_packet():
    roles, ids, points, pose = observations()
    roles['tube'].update(tip_keypoint_id=None, top_keypoint_id=None)
    points[3:5] = np.nan
    scene = build_scene(roles, ids, points, pose, [1, 0, 0])
    c = InsertionControl(scene, [0, -.7, .02], [.85, .7, .9])
    result = c.step([0, 0], .02, pose, points=points, ids=ids,
                    frame_metadata=metadata(31), paired_pose=pose)
    assert scene['tube_landmark_bindings']['tip']['role_source'] == 'axis_reference_fallback'
    np.testing.assert_array_equal(scene['stem_bottom'], points[2])
    tip = result['observation']['flowers']['tube_01']['tip']
    np.testing.assert_array_equal(tip['xyz'], points[2])
    assert tip['source'] == 'rgbd' and tip['role_source'] == 'axis_reference_fallback'
    assert c.core.u is not None
    assert not result['observation']['semantic_role_verified']


def test_occluded_floor_uses_only_previously_observed_static_floor_with_reobserved_rim():
    c, _, ids, points, pose = fixture()
    hidden = points.copy(); hidden[9] = np.nan
    result = c.step([0, 0], .02, pose, points=hidden, ids=ids,
                    frame_metadata=metadata(31), paired_pose=pose)
    floor = result['observation']['vases']['cup_01']['floor']
    assert floor['source'] == 'static_rgbd'
    assert floor['tip_gap']['floor_observed_frame'] == 30
    assert floor['tip_gap']['rim_reobserved']
    assert floor['tip_gap']['geometry_pair_valid']
    # Moving the rim does not translate an unseen floor into a new location.
    moved = hidden.copy(); moved[5:9, 0] += .01
    result = c.step([0, 0], .02, pose, points=moved, ids=ids,
                    frame_metadata=metadata(32), paired_pose=pose)
    assert result['observation']['vases']['cup_01']['floor']['source'] == 'unknown'



def test_real_adapter_executes_original_insertion_and_vertical_withdrawal_from_fresh_frames():
    c, _, ids, points, pose = fixture(1)
    step(c, ids, points, pose, 31)
    entered = False
    for index in range(32, 800):
        delta = c.mouths[0, :2]-c.core.u
        heading = (delta/np.linalg.norm(delta) if np.linalg.norm(delta) > .003
                   else c.core._inward)
        result = step(c, ids, points, pose, index, c.core.table_mapping.T @ heading)
        pose = result['pose']
        assert result['gripper'] is None and result['frame_consumed']
        entered |= result['phase'] == 'insert'
        if c.core.tip_command[2] < .04:
            break
    assert entered and c.core.tip_command[2] < .04
    assert result['guidance_source'] == 'visual'
    assert np.linalg.norm(c.core.tip_command[:2]-c.mouths[0, :2]) < .012
    old_xy = pose[:2].copy()
    outward = -(c.core.table_mapping.T @ c.core._inward)
    withdrew = False
    for index2 in range(index+1, index+150):
        result = step(c, ids, points, pose, index2, outward)
        pose = result['pose']
        if result['phase'] == 'withdraw':
            withdrew = True
            np.testing.assert_allclose(pose[:2], old_xy, atol=1e-10)
        if withdrew and result['phase'] == 'transit':
            break
    assert withdrew and c.core.phase == 'transit'
    assert c.core.tip_command[2] > c.mouths[0, 2]+.02


def test_functional_floor_is_not_rejected_for_height_order_or_xy_offset():
    c, _, ids, points, pose = fixture()
    changed = points.copy(); changed[9] = [.52, -.17, .121]
    result = c.step([0, 0], .02, pose, points=changed, ids=ids,
                    frame_metadata=metadata(31), paired_pose=pose)
    assert result['frame_consumed']
    np.testing.assert_array_equal(result['observation']['vases']['cup_01']['floor']['xyz'], changed[9])
    assert not result['observation']['vases']['cup_01']['floor']['semantic_role_verified']
    assert 'front_rim' not in result['observation']['vases']['cup_01']


def test_large_measured_lag_preserves_hardware_adapter_stop():
    c, _, ids, points, pose = fixture()
    pose[0] += .021
    with pytest.raises(ValueError, match='not followed'):
        step(c, ids, points, pose, 31)


def cached_floor_handoff():
    roles, ids, points, pose = observations(1)
    cache = {'cup_01': dict(xyz=points[9].tolist(), rim=[.5, -.15, .08],
                           frame=10, captured_at=3.)}
    hidden = points.copy(); hidden[9] = np.nan
    scene = build_scene(roles, ids, hidden, pose, [1, 0, 0],
                        dict(tube_radius_m=.004, cup_inner_depths_m=[.08], observed_floor_cache=cache))
    scene.update(frame_id=30, captured_at=10., paired_robot_received_at=10.)
    return scene, ids, points, hidden, pose


def test_floor_observed_before_grasp_survives_occluded_handoff_with_original_provenance():
    scene, ids, points, hidden, pose = cached_floor_handoff()
    assert scene['floor_sources'] == ['cached_keypoint_estimate']
    c = InsertionControl(scene, [0, -.7, .02], [.85, .7, .9])
    result = c.step([0, 0], .02, pose, points=hidden, ids=ids,
                    frame_metadata=metadata(31), paired_pose=pose)
    floor = result['observation']['vases']['cup_01']['floor']
    assert floor['source'] == 'static_rgbd'
    assert floor['observed_frame'] == floor['tip_gap']['floor_observed_frame'] == 10
    assert floor['observed_captured_at'] == floor['tip_gap']['floor_observed_captured_at'] == 3.
    np.testing.assert_allclose(floor['xyz'], points[9])
    # Later direct observation replaces the old floor, not its historical stamp.
    current = points.copy(); current[9, 2] += .001
    c.step([0, 0], .02, pose, points=current, ids=ids,
           frame_metadata=metadata(32), paired_pose=pose)
    result = c.step([0, 0], .02, pose, points=hidden, ids=ids,
                    frame_metadata=metadata(33), paired_pose=pose)
    floor = result['observation']['vases']['cup_01']['floor']
    assert floor['source'] == 'static_rgbd' and floor['observed_frame'] == 32
    assert floor['observed_captured_at'] == metadata(32)['captured_at']
    np.testing.assert_allclose(floor['xyz'], current[9])


def test_numeric_depth_without_keypoint_observation_cannot_create_geometry():
    scene, ids, points, hidden, pose = cached_floor_handoff()
    geometry = deepcopy(scene['geometry'])
    geometry.pop('observed_floor_cache')
    with pytest.raises(ValueError, match='not visible'):
        build_scene(scene['roles'], ids, hidden, pose, [1, 0, 0], geometry)


def test_moved_cup_at_handoff_does_not_reuse_old_floor_coordinates():
    scene, ids, points, hidden, pose = cached_floor_handoff()
    scene['mouths'][0][0] += .006
    c = InsertionControl(scene, [0, -.7, .02], [.85, .7, .9])
    assert c.static_floors == {}


@pytest.mark.parametrize('change', [
    {'frame': 31}, {'frame': True}, {'frame': 0}, {'captured_at': 11.},
    {'captured_at': float('nan')}, {'captured_at': -1.}, {'captured_at': 10.},
    {'frame': 30, 'captured_at': 3.}, {'xyz': [0., 0.]}, {'rim': [0., float('nan'), .08]},
])
def test_invalid_or_future_floor_cache_cannot_authorize_insertion(change):
    scene, _, _, _, _ = cached_floor_handoff()
    scene['geometry']['observed_floor_cache']['cup_01'].update(change)
    with pytest.raises(ValueError, match='Observed floor cache'):
        InsertionControl(scene, [0, -.7, .02], [.85, .7, .9])


def test_functional_landmarks_accept_one_point_and_nonphysical_41mm_height_order():
    roles, ids, points, pose = observations(1)
    roles['cups'][0].update(mouth_keypoint_ids=[5], floor_keypoint_ids=[6])
    points[5] = [.41, -.17, .10]
    points[6] = [.43, -.13, .141]
    scene = build_scene(roles, ids, points, pose, [1, 0, 0])
    np.testing.assert_array_equal(scene['mouths'][0], points[5])
    np.testing.assert_array_equal(scene['bases'][0], points[6])
    assert scene['floor_sources'] == ['keypoint_estimate']
    assert scene['tube_radius_m'] is None
    assert not scene['semantic_role_verified']
    assert scene['geometry_policy'] == 'functional_keypoint_estimate'
    assert 'rim_fits' not in scene


def test_noncircular_nonhorizontal_multiple_points_use_full_xyz_mean():
    roles, ids, points, pose = observations(1)
    roles['cups'][0].update(mouth_keypoint_ids=[5, 6, 7], floor_keypoint_ids=[6, 8])
    points[5:9] = [[.40, -.1, .05], [.43, -.12, .13], [.49, -.08, .10], [.53, -.05, .19]]
    scene = build_scene(roles, ids, points, pose, [1, 0, 0])
    np.testing.assert_allclose(scene['mouths'][0], points[[5, 6, 7]].mean(axis=0))
    np.testing.assert_allclose(scene['bases'][0], points[[6, 8]].mean(axis=0))
    assert scene['landmark_bindings'][0]['method'] == 'arithmetic_mean_xyz'
    c = InsertionControl(scene, [0, -.7, .02], [.85, .7, .9])
    result = c.step([0, 0], .02, pose, ids=ids, points=points,
                    frame_metadata=metadata(31), paired_pose=pose)
    np.testing.assert_allclose(result['observation']['vases']['cup_01']['rim']['xyz'], points[[5, 6, 7]].mean(axis=0))
    np.testing.assert_allclose(result['observation']['vases']['cup_01']['floor']['xyz'], points[[6, 8]].mean(axis=0))


def test_mouth_and_floor_may_use_same_keypoints_without_shape_certification():
    roles, ids, points, pose = observations(1)
    roles['cups'][0].update(mouth_keypoint_ids=[5, 6], floor_keypoint_ids=[5, 6])
    scene = build_scene(roles, ids, points, pose, [1, 0, 0])
    np.testing.assert_array_equal(scene['mouths'], scene['bases'])


@pytest.mark.parametrize('mutation', ['nonfinite', 'absent', 'empty', 'zero_axis'])
def test_functional_geometry_still_rejects_missing_invalid_or_degenerate_input(mutation):
    roles, ids, points, pose = observations(1)
    if mutation == 'nonfinite': points[5] = np.nan
    if mutation == 'absent': roles['cups'][0]['floor_keypoint_ids'] = [12345]
    if mutation == 'empty': roles['cups'][0]['mouth_keypoint_ids'] = []
    if mutation == 'zero_axis': points[3] = points[4]
    with pytest.raises(ValueError):
        build_scene(roles, ids, points, pose, [1, 0, 0])


def test_short_nonzero_axis_is_accepted_without_physical_length_gate():
    roles, ids, points, pose = observations(1)
    points[3] = points[4]+[0, 0, .005]
    scene = build_scene(roles, ids, points, pose, [1, 0, 0])
    assert scene['tube_length_m'] == pytest.approx(.005)
    c = InsertionControl(scene, [0, -.7, .02], [.85, .7, .9])
    result = c.step([0, 0], .02, pose, ids=ids, points=points,
                    frame_metadata=metadata(31), paired_pose=pose)
    assert result['frame_consumed'] and c.core.u is not None
