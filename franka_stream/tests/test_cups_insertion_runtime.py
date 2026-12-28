"""Offline integration of VLM stages, grasp actions and visual insertion handoff."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cups.control import Controller
from cups.grasp_selection import NoFeasibleGraspError
from cups.insertion_runtime import InsertionExperiment
from cups.run import Experiment


POSE = np.array([.4, 0., .25, 0., 0., 0., 1.])


def snapshot(stamp=100., pose=None):
    # No width/contact/object-identity evidence is needed to judge the grasp.
    return dict(pose=POSE.copy() if pose is None else np.asarray(pose).copy(),
                age=.001, received_at=stamp, F_T_EE=np.eye(4), q=np.array([0., 0., 0., -1.6, 0., 1.6, 0.]))


def input_state():
    # No LB field and no new A; this must suffice after a finished grasp action.
    return dict(stick=np.zeros(2), a_pressed=False, enabled=True)


TUBE = dict(tip=[.4, 0., .15], top=[.4, 0., .35], length_m=.2, radius_m=.007, tip_radius_m=.008)
CUP = dict(center=[.55, .1, .14], radius_m=.034, outer_radius_m=.038, floor_z=.06, area_m2=.008,
           rim_arc_deg=180., outline_rms_m=.001)
HIDDEN = dict(error='not visible')


def bound_sample(frame_id=10, captured_at=99., tube=TUBE, cup=CUP):
    points = np.array([[.4, 0., .25], [.4, 0., .35], [.4, 0., .15],
                       [.595, .1, .20], [.55, .145, .20], [.505, .1, .20],
                       [.55, .055, .20], [.55, .1, .10]])
    arrays = dict(depth=np.ones((2, 2)), intrinsic=np.eye(3), T_base_camera=np.eye(4),
                  rgb=np.zeros((2, 2, 3), dtype=np.uint8))
    frame = dict(frame_id=frame_id, captured_at=captured_at, arrays=arrays)
    return dict(frame=frame, points=points, masks=np.ones((len(points), 2, 2), dtype=bool),
                shapes=dict(tubes={'10': deepcopy(tube)}, cups={'20': deepcopy(cup)}))


def tracked(exp, sample):
    frame = sample['frame']
    reply = dict(payload=dict(frame_id=frame['frame_id'], captured_at=frame['captured_at'],
                              ids=exp.tracking_ids.copy(), shapes=sample['shapes']),
                 arrays={name: sample[name] for name in ('points', 'masks')})
    exp.sample = exp.bind_observation(frame, reply)


@pytest.fixture
def experiment(tmp_path):
    args = SimpleNamespace(session=str(tmp_path), live=True, headless=True,
                           bounds_min=[0., -.7, .02], bounds_max=[.85, .7, .9],
                           task="抓住黑色管子并插入杯子", insertion_speed=.01)
    exp = InsertionExperiment(args)
    exp.ids, exp.names, exp.weights = [2], ['tube_01'], [1.]
    exp.tracking_ids = [2, 1, 0, 3, 4, 5, 6, 7]
    exp.roles = dict(stages=['pick', 'insert'], plan=dict(status='ok', subtasks=[], note='mock compiled plan'),
                     tubes=[dict(object_name='tube_01', mask_id=10, weight=1., grasp_keypoint_id=2,
                                 axis_from_keypoint_id=1, axis_toward_tip_keypoint_id=0,
                                 tip_keypoint_id=0, top_keypoint_id=1)],
                     cups=[dict(object_name='cup_01', mask_id=20, mouth_keypoint_ids=[3, 4, 5, 6],
                                weight=1.)],
                     ids=exp.tracking_ids.copy(), mask_ids=[10, 10, 10, 20, 20, 20, 20, 20])
    exp.plan_stages = ['pick', 'insert']
    exp.grasps = [dict(keypoint_index=2, pregrasp_pose_world=[.33, 0., .25, 0., 0., 0., 1.],
                       close_pose_world=POSE.tolist(), width_m=.03,
                       validation=dict(F_T_EE=np.eye(4).tolist(), F_T_TCP=np.eye(4).tolist()))]
    exp.controller = Controller(exp.grasps, exp.weights, [1., 0., 0.])
    exp.controller.hold_pose = POSE.copy()
    exp.controller.phase = 'closing'
    exp.handle = object()
    exp.robot, exp.pad = Mock(), Mock()
    exp.robot.snapshot.return_value = snapshot()
    exp.future = Mock(side_effect=AssertionError('Unexpected model or worker call'))
    for i in range(5):
        tracked(exp, bound_sample(6+i, 98.6+.1*i))
    with patch.object(Experiment, 'plan_initial_grasps'):
        exp.plan_initial_grasps()
    yield exp
    exp.close()


@pytest.mark.parametrize('stages', [['pick'], ['pick', 'insert']])
def test_compiled_model_stages_and_task_are_consumed_without_forcing_insert(experiment, stages):
    exp = experiment
    compiled = deepcopy(exp.roles)
    compiled['stages'] = stages
    if stages == ['pick']:
        compiled['cups'] = []
        compiled['ids'], compiled['mask_ids'] = [2, 1, 0], [10, 10, 10]
    exp.future = Mock(return_value=compiled)
    selected = exp.select_semantics(dict(payload=dict(frame_id=10), arrays={}), {})
    assert exp.future.call_args.args[-1] == exp.task
    assert exp.plan_stages == stages
    assert selected == [dict(keypoint_index=2, mask_id=10, weight=1., object_name='tube_01')]
    assert exp.tracking_selection(selected) == (compiled['ids'], compiled['mask_ids'])
    record = json.loads((exp.directory/'compiled-plan.json').read_text())
    assert record['stages'] == stages and record['source'] == 'VLM_validated_plan'
    assert record['task'] == exp.task


def test_pick_only_does_not_require_cup_geometry_or_enter_insertion(experiment):
    exp = experiment
    exp.plan_stages = ['pick']
    exp.roles['cups'] = []
    with patch.object(Experiment, 'plan_initial_grasps') as original, \
         patch('cups.insertion_runtime.build_scene') as build:
        exp.plan_initial_grasps()
    original.assert_called_once_with()
    build.assert_not_called()
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.):
        result = exp.compute_target(input_state(), snapshot(), dict(status='succeeded', error=''), .02)
    assert result['phase'] == 'grasp_complete' and result['gripper'] is None
    assert exp.stage == 'grasp' and exp.insertion_requested_at is None
    exp.future.assert_not_called()
    exp.robot.gripper_start.assert_not_called()


def test_worker_is_told_which_whole_objects_to_measure(experiment):
    assert experiment.measured_shapes() == dict(
        tubes=[dict(mask_id=10, axis_ids=[[0, 1], [0, 1]])], cup_mask_ids=[20])
    experiment.roles['tubes'][0].update(tip_keypoint_id=None)
    assert experiment.measured_shapes()['tubes'][0]['axis_ids'] == [[0, 1]]
    experiment.plan_stages = ['pick']
    assert experiment.measured_shapes() is None


def test_planning_waits_until_tube_and_cups_are_measured(experiment):
    exp = experiment
    exp.cup_tracks.clear()
    exp.tube_views.clear()
    exp.tubes.clear()
    tracked(exp, bound_sample(20, 100., cup=dict(error='Not enough of a round rim is visible')))
    views = [bound_sample(21+i, 100.1+.1*i) for i in range(5)]
    exp.camera = SimpleNamespace(latest=Mock(side_effect=[view['frame'] for view in views]))
    exp.vision = Mock()
    replies = [dict(payload=dict(frame_id=view['frame']['frame_id'], captured_at=view['frame']['captured_at'],
                                 ids=exp.tracking_ids, shapes=view['shapes']),
                    arrays={name: view[name] for name in ('points', 'masks')}) for view in views]
    with patch.object(exp, 'wait', side_effect=lambda poll, status: poll()), \
         patch.object(exp, 'exchange', side_effect=replies), \
         patch.object(Experiment, 'plan_initial_grasps') as original:
        exp.plan_initial_grasps()
    original.assert_called_once_with()
    record = json.loads((exp.directory/'initial-insertion-geometry.json').read_text())
    np.testing.assert_allclose(record['cups']['cup_01']['center'], CUP['center'])
    np.testing.assert_allclose(record['tubes']['tube_01']['tip'], TUBE['tip'])
    exp.robot.gripper_start.assert_not_called()


@pytest.mark.parametrize('cup, text', [(dict(error='Not enough of a round rim is visible'), 'cup_01: Not enough'),
                                       (dict(CUP, radius_m=.014, outer_radius_m=.018), 'no room for this tube')])
def test_unusable_cup_stops_before_any_grasp_is_planned(experiment, cup, text):
    exp = experiment
    exp.cup_tracks.clear()
    for i in range(5):
        tracked(exp, bound_sample(20+i, 100.+.1*i, cup=cup))
    with patch('cups.insertion_runtime.SHAPE_WAIT_S', -1.), \
         patch.object(Experiment, 'plan_initial_grasps') as original, \
         pytest.raises((RuntimeError, ValueError), match=text):
        exp.plan_initial_grasps()
    original.assert_not_called()


@pytest.mark.parametrize('status', ['succeeded', 'failed'])
def test_terminal_grasp_starts_handoff_without_second_a_lb_or_grasp_classification(experiment, status):
    exp = experiment
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.):
        result = exp.compute_target(input_state(), snapshot(), dict(status=status, error=''), .02)
    assert result['phase'] == 'lift'
    assert exp.stage == 'carry' and exp.insertion_requested_at == 100.
    np.testing.assert_array_equal(result['pose'], POSE)
    assert result['gripper'] is None and exp.insertion is not None
    assert not exp.pad.gate.centered
    exp.robot.gripper_start.assert_not_called()
    exp.robot.gripper_cancel.assert_not_called()
    exp.future.assert_not_called()


def test_preview_never_handoffs_into_execution(experiment):
    exp = experiment
    exp.args.live = False
    result = exp.compute_target(input_state(), snapshot(), dict(status='succeeded', error=''), .02)
    assert result['phase'] == 'grasp_complete' and exp.stage == 'grasp'
    assert exp.insertion_requested_at is None


@pytest.mark.parametrize('stage,phase', [('grasp', 'approach'), ('grasp', 'advancing'),
    ('grasp', 'initial_opening'), ('grasp', 'initial_cancelling'), ('grasp', 'waiting_cancel'),
    ('grasp', 'closing'), ('grasp', 'grasp_complete'), ('grasp', 'capture_stopped'),
    ('carry', 'transit'), ('carry', 'insert'), ('carry', 'withdraw')])
def test_b_replans_every_nonfault_stage_without_repeating_models_or_opening(experiment, stage, phase):
    exp = experiment
    exp.stage, exp.controller.phase = stage, phase
    original_roles, original_stages = deepcopy(exp.roles), exp.plan_stages.copy()
    old_grasps = deepcopy(exp.grasps)
    feedback = dict(status='succeeded', error='')
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.):
        assert exp.request_replan(snapshot(), feedback)
    assert exp.stage == 'grasp' and exp.controller.phase == 'replanning'
    assert exp.replan_requested_at == 100. and exp.grasps == []
    assert exp.roles == original_roles and exp.plan_stages == original_stages
    assert exp.insertion is None
    fresh = deepcopy(exp.sample)
    fresh['frame'].update(frame_id=11, captured_at=100.1)
    exp.install_grasps(fresh, old_grasps)
    assert exp.controller.phase == 'approach' and not exp.controller._needs_open
    assert exp.handle is None and exp.replan_requested_at is None
    exp.future.assert_not_called()
    exp.robot.gripper_start.assert_not_called()
    exp.robot.gripper_cancel.assert_not_called()
    events = (exp.directory/'events.jsonl').read_text()
    assert '"vlm_repeated": false' in events


@pytest.mark.parametrize('terminal', ['cancelled', 'succeeded', 'failed'])
def test_b_waits_for_terminal_action_after_cancel_request_before_replanning(experiment, terminal):
    exp = experiment
    original_handle = exp.handle
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.):
        assert exp.request_replan(snapshot(), dict(status='pending', error=''))
        first = exp.compute_target(input_state(), snapshot(), dict(status='pending', error=''), .02)
    assert first['phase'] == 'replan_cancel' and first['gripper'] == {'kind': 'cancel'}
    assert exp.handle is original_handle and exp.replan_requested_at is None
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.1):
        waiting = exp.compute_target(input_state(), snapshot(100.1),
                                     dict(status='pending', error='', cancel_accepted=True), .02)
    assert waiting['phase'] == 'replan_cancel' and waiting['gripper'] is None
    assert exp.handle is original_handle and exp.replan_requested_at is None
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.2):
        ready = exp.compute_target(input_state(), snapshot(100.2), dict(status=terminal, error=''), .02)
    assert ready['phase'] == 'replanning' and ready['gripper'] is None
    assert exp.replan_requested_at == 100.2 and not exp.pending_b_cancel
    assert exp.handle is original_handle  # Goal is released only when new candidates are installed.
    exp.robot.gripper_start.assert_not_called()
    exp.future.assert_not_called()


@pytest.mark.parametrize('feedback,elapsed', [
    (dict(status='rejected', error='cancel rejected'), .1),
    (dict(status='timeout', error='terminal unknown'), .1),
    (dict(status='error', error='transport lost'), .1),
    (dict(status='cancelled', error='unconfirmed stop'), .1),
    (dict(status='pending', error=''), 5.01)])
def test_cancel_rejection_error_and_timeout_never_allow_parallel_action(experiment, feedback, elapsed):
    exp = experiment
    original_handle = exp.handle
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.):
        assert exp.request_replan(snapshot(), dict(status='pending', error=''))
        exp.compute_target(input_state(), snapshot(), dict(status='pending', error=''), .02)
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.+elapsed), \
         pytest.raises(RuntimeError, match='cancellation not confirmed'):
        exp.compute_target(input_state(), snapshot(100.+elapsed), feedback, .02)
    assert exp.handle is original_handle and exp.replan_requested_at is None
    assert exp.stage == 'grasp'
    exp.robot.gripper_start.assert_not_called()
    exp.future.assert_not_called()


def test_new_candidates_must_postdate_b_without_changing_plan_or_ids(experiment):
    exp = experiment
    old_grasps = deepcopy(exp.grasps)
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.):
        exp.request_replan(snapshot(), dict(status='succeeded', error=''))
    with pytest.raises(RuntimeError, match='frame captured after B'):
        exp.install_grasps(exp.sample, old_grasps)
    assert exp.replan_requested_at == 100. and exp.controller.phase == 'replanning'
    exp.future.assert_not_called()


def close_gripper(exp, measured=None, now=100.):
    with patch('cups.insertion_runtime.time.monotonic', return_value=now):
        return exp.compute_target(input_state(), snapshot(now, measured), dict(status='succeeded', error=''), .02)


def test_handoff_binds_the_last_whole_view_at_measured_close_and_holds_first_tick(experiment):
    exp = experiment
    tracked(exp, bound_sample(11, 99.1, tube=HIDDEN, cup=HIDDEN))
    # The approaching hand hides the lower end: the tube only looks shorter.
    tracked(exp, bound_sample(12, 99.2, tube=dict(TUBE, tip=[.4, 0., .2], length_m=.15)))
    closure = POSE.copy()
    closure[0] += .024
    closure[3:] = [0., 1., 0., 0.]  # invert the local tip direction
    result = close_gripper(exp, closure)
    scene = exp.insertion.scene
    np.testing.assert_array_equal(result['pose'], closure)
    np.testing.assert_allclose(scene['tube']['ends_in_ee_m'][0], [.024, 0., .1], atol=1e-12)
    np.testing.assert_allclose(exp.insertion.held_endpoints(closure), [[.4, 0., .15], [.4, 0., .35]])
    np.testing.assert_allclose(exp.insertion.mouths, [CUP['center']])
    assert scene['tube_reference'] == dict(frame_id=10, captured_at=99., source='rgbd')
    assert scene['closed_at'] == scene['robot_received_at'] == 100.
    assert not scene['physical_grasp_validated']
    assert json.loads((exp.directory/'insertion-handoff-1.json').read_text()) == scene
    assert exp.handoff_count == 1 and exp.stage == 'carry'
    assert not exp.pad.gate.update([1,0], False, False)['enabled']
    exp.robot.gripper_start.assert_not_called()


def test_upright_tube_twisted_by_slanted_jaws_is_stood_up_from_its_closed_direction(experiment):
    exp = experiment
    closure = POSE.copy()
    closure[3:] = Rotation.from_euler('x', 40., degrees=True).as_quat()  # jaw axis 40 deg above horizontal
    close_gripper(exp, closure)
    jaw = Rotation.from_quat(closure[3:]).apply([0., 1., 0.])
    tip, top = exp.insertion.held_endpoints(closure)
    axis = (top-tip)/np.linalg.norm(top-tip)
    assert abs(axis @ jaw) < 1e-9 and np.linalg.norm(top-tip) == pytest.approx(.2)
    assert np.degrees(np.arccos(axis[2])) == pytest.approx(40.)
    seating = exp.insertion.scene['tube_seating']
    assert seating['turned_by_closing_deg'] == pytest.approx(40.) and seating['measured'] is False
    np.testing.assert_allclose(seating['ends_before_closing_m'], [[.4, 0., .15], [.4, 0., .35]])
    pose, now = closure, 100.
    for _ in range(3000):
        now += .02
        with patch('cups.insertion_runtime.time.monotonic', return_value=now):
            pose = exp.compute_target(input_state(), snapshot(now, pose), None, .02)['pose']
        if exp.insertion.ready_stage is None:
            break
    assert exp.insertion.ready_stage is None
    tip, top = exp.insertion.held_endpoints(pose)
    assert (top-tip)[2]/np.linalg.norm(top-tip) > np.cos(np.deg2rad(.6))
    assert (Rotation.from_quat(pose[3:])*Rotation.from_quat(closure[3:]).inv()).magnitude() == pytest.approx(np.deg2rad(40.), abs=.01)


def test_whole_views_after_closing_refine_the_pad_estimate(experiment):
    exp = experiment
    closure = POSE.copy()
    closure[3:] = Rotation.from_euler('x', 40., degrees=True).as_quat()
    close_gripper(exp, closure)
    wrist = Rotation.from_quat(closure[3:])
    # The camera sees the tube 5 degrees further round within the pad plane.
    turn = Rotation.from_euler('y', 5., degrees=True)
    local = turn.apply(exp.insertion.local_ends)
    ends = closure[:3]+wrist.apply(local)
    for i in range(5):
        stamp = 100.02+.1*i
        tracked(exp, bound_sample(11+i, stamp, tube=dict(TUBE, tip=ends[0].tolist(), top=ends[1].tolist())))
        with patch('cups.insertion_runtime.time.monotonic', return_value=stamp+.02), \
             patch.object(exp.insertion, '_get_ready', return_value=''):
            exp.compute_target(input_state(), snapshot(stamp, closure), None, .02)
    np.testing.assert_allclose(exp.insertion.local_ends, local, atol=1e-9)


def test_moved_tube_and_cup_are_followed_until_the_hand_closes(experiment):
    exp = experiment
    tracked(exp, bound_sample(11, 99.2, tube=dict(TUBE, tip=[.41, 0., .15], top=[.41, 0., .35]), cup=HIDDEN))
    for i in range(5):
        tracked(exp, bound_sample(12+i, 99.3+.1*i, tube=HIDDEN, cup=dict(CUP, center=[.55, .13, .14])))
    close_gripper(exp)
    assert exp.insertion.scene['tube_reference']['frame_id'] == 11
    np.testing.assert_allclose(exp.insertion.held_endpoints(POSE)[0], [.41, 0., .15])
    np.testing.assert_allclose(exp.insertion.mouths[0], [.55, .13, .14])


@pytest.mark.parametrize('change', [dict(area_m2=.0068), dict(outer_radius_m=.046), dict(center=[.56, .13, .16])])
def test_partly_hidden_cup_keeps_its_place(experiment, change):
    exp = experiment
    for i in range(10):
        tracked(exp, bound_sample(11+i, 99.1+.01*i, cup=dict(dict(CUP, center=[.56, .13, .14]), **change)))
    np.testing.assert_allclose(exp.cup_tracks['cup_01'].value['center'], CUP['center'])


def test_b_while_carrying_keeps_estimated_attachment_until_next_observation(experiment):
    exp = experiment
    close_gripper(exp)
    moved = POSE.copy()
    moved[1] += .08
    old_grasps = deepcopy(exp.grasps)
    with patch('cups.insertion_runtime.time.monotonic', return_value=101.):
        assert exp.request_replan(snapshot(101., moved), dict(status='succeeded', error=''))
    tracked(exp, bound_sample(12, 101.1, tube=HIDDEN))
    exp.install_grasps(exp.sample, old_grasps)
    exp.controller.phase = 'closing'
    moved[1] += .02
    close_gripper(exp, moved, now=101.2)
    scene = exp.insertion.scene
    assert scene['tube_reference']['source'] == 'held_fk_at_replan' and scene['tube_seating'] is None
    np.testing.assert_allclose(scene['tube']['ends_in_ee_m'][0], [0., 0., -.1], atol=1e-12)
    np.testing.assert_allclose(exp.insertion.held_endpoints(moved)[0], [.4, .10, .15])
    assert exp.handoff_count == 2


def test_tube_put_down_after_b_is_found_again(experiment):
    exp = experiment
    close_gripper(exp)
    old_grasps = deepcopy(exp.grasps)
    with patch('cups.insertion_runtime.time.monotonic', return_value=101.):
        assert exp.request_replan(snapshot(101.), dict(status='succeeded', error=''))
    tracked(exp, bound_sample(12, 101.1, tube=dict(TUBE, tip=[.42, 0., .15], top=[.42, 0., .35])))
    exp.install_grasps(exp.sample, old_grasps)
    exp.controller.phase = 'closing'
    close_gripper(exp, now=101.2)
    assert exp.insertion.scene['tube_reference'] == dict(frame_id=12, captured_at=101.1, source='rgbd')
    np.testing.assert_allclose(exp.insertion.held_endpoints(POSE)[0], [.42, 0., .15])


def test_vision_payload_stays_bound_to_exact_frame_and_ids(experiment):
    exp = experiment
    full = bound_sample(11, 99.1)
    reply = dict(payload=dict(frame_id=11, captured_at=99.1, ids=exp.tracking_ids.copy(), shapes=full['shapes']),
                 arrays=dict(points=full['points'].copy(), masks=full['masks'].copy()))
    tube_only = exp.bind_observation(full['frame'], reply)
    np.testing.assert_array_equal(tube_only['points'], full['points'][:1])
    assert len(tube_only['masks']) == 1 and len(exp.full_sample['masks']) == len(exp.tracking_ids)
    bad = deepcopy(reply)
    bad['payload']['captured_at'] += .1
    with pytest.raises(ValueError, match='different frame'):
        exp.bind_observation(full['frame'], bad)


def test_each_view_is_used_once_with_the_pose_of_its_capture_time(experiment):
    exp = experiment
    close_gripper(exp)
    tracked(exp, bound_sample(11, 100.1))
    early, late = POSE.copy(), POSE.copy()
    late[2] += .001
    exp.pose_history.extend([(100.05, early), (100.105, late)])
    with patch.object(exp.insertion, 'see_tube', return_value=True) as see, \
         patch('cups.insertion_runtime.time.monotonic', return_value=100.4):
        exp.compute_target(input_state(), snapshot(100.4), None, .02)
        exp.compute_target(input_state(), snapshot(100.42), None, .02)
    see.assert_called_once()
    np.testing.assert_array_equal(see.call_args.args[1], late)
    rows = [json.loads(line) for line in (exp.directory/'events.jsonl').read_text().splitlines()]
    rows = [row for row in rows if row['event'] == 'insertion_observation']
    assert len(rows) == 1 and rows[0]['tube_used'] and rows[0]['age_s'] == pytest.approx(.3)
    exp.future.assert_not_called()


def test_view_without_a_wrist_pose_at_its_time_is_not_used(experiment):
    exp = experiment
    close_gripper(exp)
    tracked(exp, bound_sample(11, 100.2))
    with patch.object(exp.insertion, 'see_tube') as see, \
         patch('cups.insertion_runtime.time.monotonic', return_value=100.4):
        exp.compute_target(input_state(), snapshot(100.4), None, .02)
    see.assert_not_called()


def test_whole_run_from_closing_to_the_cup_and_back(experiment):
    """Lift, stand up, steer in, withdraw: all through the runtime with a following arm."""
    exp = experiment
    closure = POSE.copy()
    closure[3:] = Rotation.from_euler('x', 40., degrees=True).as_quat()
    result, now, phases = close_gripper(exp, closure), 100., []
    exp.pad.gate = Mock()
    target = np.array(CUP['center'][:2])

    def tick(stick):
        nonlocal result, now
        now += .02
        with patch('cups.insertion_runtime.time.monotonic', return_value=now):
            result = exp.compute_target(dict(input_state(), stick=stick), snapshot(now, result['pose']), None, .02)
        if not phases or phases[-1] != result['phase']:
            phases.append(result['phase'])

    while exp.insertion.core is None:
        tick(np.zeros(2))

    for goal in (target, np.array([.42, 0.])):
        while np.linalg.norm(goal-exp.insertion.core.u) > 3e-4:
            error = goal-exp.insertion.core.u
            tick(exp.insertion.core.table_mapping.T @ error/max(np.linalg.norm(error), .01*.02))
        tip = exp.insertion.held_endpoints(result['pose'])[0]
        if goal is target:
            np.testing.assert_allclose(tip, [*target, CUP['floor_z']+.022], atol=1e-3)
    assert tip[2] == pytest.approx(CUP['center'][2]+.05, abs=1e-3)
    assert phases == ['lift', 'upright', 'transit', 'insert', 'transit']
    assert exp.display_state()['selected'] == 0
    exp.robot.gripper_start.assert_not_called()


def test_keypoint_height_limit_never_lowers_commanded_pose_limit(experiment, tmp_path):
    config = experiment.vision_config()
    assert config['bounds_min'] == [0., -.7, -.03]
    assert config['bounds_max'] == [.85, .7, .9]
    assert config['num_candidates_per_mask'] == 24
    # IK validation, the publish guard and insertion all read this one.
    assert experiment.bounds_min.tolist() == [0., -.7, .02]
    for index, value in enumerate((.01, float('nan'), .9)):
        args = SimpleNamespace(**dict(vars(experiment.args), session=str(tmp_path/str(index)),
                                      keypoint_min_z=value))
        if value == .01:
            assert InsertionExperiment(args).vision_config()['bounds_min'][2] == .01
        else:
            with pytest.raises(ValueError, match='Keypoint minimum Z'):
                InsertionExperiment(args)


def test_handoff_starts_automatic_lift_and_b_stops_it_without_gripper_command(experiment):
    exp = experiment
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.):
        exp.compute_target(input_state(), snapshot(), dict(status='succeeded', error=''), .02)
    assert exp.insertion.ready_stage == 'lift'
    pose = POSE.copy()
    for i in range(1, 6):
        with patch('cups.insertion_runtime.time.monotonic', return_value=100.+.02*i):
            result = exp.compute_target(dict(input_state(), stick=np.ones(2)), snapshot(100.+.02*i, pose), None, .02)
        assert result['phase'] == 'lift' and result['gripper'] is None
        pose = result['pose']
    assert pose[2] > POSE[2]
    np.testing.assert_allclose(pose[:2], POSE[:2])
    assert exp.request_replan(snapshot(101., pose), dict(status='succeeded', error=''))
    assert exp.stage == 'grasp' and exp.insertion is None
    np.testing.assert_allclose(exp.replan_hold_pose, pose)
    exp.robot.gripper_start.assert_not_called()


SECOND = dict(TUBE, tip=[.4, -.25, .15], top=[.4, -.25, .35], tip_radius_m=.009)
GRASPS = [dict(keypoint_index=key, object_name=name, pregrasp_pose_world=[.33, y, .25, 0., 0., 0., 1.],
               close_pose_world=[.4, y, .25, 0., 0., 0., 1.], width_m=.03, depth_m=.02, center_world=[.4, y, .25],
               keypoint_world=[.4, y, .25],
               rotation_world=np.eye(3).tolist(),
               validation=dict(F_T_EE=np.eye(4).tolist(), F_T_TCP=np.eye(4).tolist()))
          for key, name, y in ((2, 'tube_01', 0.), (10, 'tube_02', -.25))]


def two_tube_sample(frame_id, captured_at, first=TUBE, second=SECOND):
    sample = bound_sample(frame_id, captured_at, tube=first)
    more = np.array([[.4, -.25, .25], [.4, -.25, .35], [.4, -.25, .15]])
    sample['points'] = np.insert(sample['points'], 3, more, axis=0)
    sample['masks'] = np.ones((11, 2, 2), dtype=bool)
    sample['shapes']['tubes']['11'] = deepcopy(second)
    return sample


def with_two_tubes(exp, second=SECOND):
    """Two tubes fit the task; both are measured like the single one of the fixture."""
    exp.roles['tubes'][0]['weight'] = .5
    exp.roles['tubes'].append(dict(object_name='tube_02', mask_id=11, weight=.5, grasp_keypoint_id=10,
                                   axis_from_keypoint_id=9, axis_toward_tip_keypoint_id=8,
                                   tip_keypoint_id=8, top_keypoint_id=9))
    exp.ids, exp.names, exp.weights = [2, 10], ['tube_01', 'tube_02'], [.5, .5]
    exp.tracking_ids = [2, 1, 0, 10, 9, 8, 3, 4, 5, 6, 7]
    exp.tubes.clear()
    exp.tube_views.clear()
    for i in range(5):
        tracked(exp, two_tube_sample(20+i, 99.1+.1*i, second=second))


def refresh(exp, grasps, now=100.):
    with patch('cups.insertion_runtime.time.monotonic', return_value=now):
        assert exp.request_replan(snapshot(now), dict(status='succeeded', error=''))
    tracked(exp, two_tube_sample(exp.sample['frame']['frame_id']+1, now+.1))
    exp.install_grasps(exp.sample, deepcopy(grasps))
    exp.pad.gate = Mock()


def test_the_stick_chooses_the_tube_and_insertion_continues_with_that_one(experiment):
    exp = experiment
    with_two_tubes(exp)
    with patch.object(Experiment, 'plan_initial_grasps'):
        exp.plan_initial_grasps()
    refresh(exp, GRASPS)
    now, pose, feedback = 100.2, np.array([.36, -.10, .3, 0., 0., 0., 1.]), None

    def tick(stick=(0., 0.), a=False):
        nonlocal now, pose
        now += .02
        with patch('cups.insertion_runtime.time.monotonic', return_value=now):
            result = exp.compute_target(dict(stick=np.array(stick), a_pressed=a, enabled=True),
                                        snapshot(now, pose), feedback, .02)
        exp.result = result
        pose = result['pose'].copy()
        return result

    result = tick()
    assert result['selected'] == 0  # Nearest at first.
    while not (result['selected'] == 1 and result['capture_state']['ready']):
        result = tick([0., -1.])
    assert result['confidence'][1] > .5 and exp.display_state()['selected'] == 1
    result = tick(a=True)
    while result['phase'] == 'advancing':
        result = tick()
    assert result['phase'] == 'closing' and result['gripper']['kind'] == 'grasp'
    np.testing.assert_allclose(pose[:2], [.4, -.25], atol=1e-9)
    feedback = dict(status='succeeded', error='')
    assert tick()['phase'] == 'lift'
    assert exp.held == exp.insertion.scene['held'] == 'tube_02'
    assert exp.insertion.scene['tube']['tip_radius_m'] == SECOND['tip_radius_m']
    np.testing.assert_allclose(exp.insertion.held_endpoints(pose), [SECOND['tip'], SECOND['top']], atol=1e-9)
    assert [label for label, _ in exp.display_state()['markers']] == ['cup_01 opening', 'tube_02 tip', 'tube_02 top']
    # Only views of the held tube refine it; the other one stays where it stands.
    tracked(exp, two_tube_sample(40, now, second=HIDDEN))
    with patch.object(exp.insertion, 'see_tube') as see:
        tick()
    see.assert_not_called()
    while exp.insertion.core is None:
        result = tick()
    assert exp.insertion.held_endpoints(pose)[0][2] == pytest.approx(CUP['center'][2]+.05, abs=2e-3)
    while result['phase'] != 'insert':
        error = np.array(CUP['center'][:2])-exp.insertion.core.u
        result = tick(exp.insertion.core.table_mapping.T @ error/np.linalg.norm(error))
    # B: the held tube is where the hand holds it, the other one where it was seen.
    with patch('cups.insertion_runtime.time.monotonic', return_value=now):
        assert exp.request_replan(snapshot(now, pose), feedback)
    assert exp.tubes['tube_02']['source'] == 'held_fk_at_replan' and exp.tubes['tube_01']['source'] == 'rgbd'
    np.testing.assert_allclose(exp.tubes['tube_01']['tip'], TUBE['tip'])


@pytest.mark.parametrize('second, text', [(HIDDEN, 'tube_02: not visible'),
                                          (dict(SECOND, tip_radius_m=.03), 'tube_02 into cup_01: .* no room')])
def test_a_tube_that_cannot_be_inserted_stops_before_any_grasp_is_planned(experiment, second, text):
    exp = experiment
    with_two_tubes(exp, second)
    with patch('cups.insertion_runtime.SHAPE_WAIT_S', -1.), \
         patch.object(Experiment, 'plan_initial_grasps') as original, \
         pytest.raises((RuntimeError, ValueError), match=text):
        exp.plan_initial_grasps()
    original.assert_not_called()


def plan_with(exp, outcomes, moved=None):
    """Run the real planning loop; ``outcomes`` says for each tube whether each generation finds a grasp.

    After ``moved`` views the first tube stands 5 cm further away.
    """
    order, views, clock = [], [], [200.]
    outcomes = {name: iter(results) for name, results in outcomes.items()}

    def generate(sample, detected):
        name, = sample['names']
        assert len(sample['points']) == len(sample['masks']) == 1
        order.append(name)
        clock[0] += 1.
        if not next(outcomes[name]):
            raise NoFeasibleGraspError('No feasible grasp for '+name)
        return [dict(deepcopy(GRASPS[exp.names.index(name)]), keypoint_world=sample['points'][0].tolist())]

    def next_view():
        clock[0] += 1.
        view = two_tube_sample(exp.sample['frame']['frame_id']+1, clock[0])
        views.append(view)
        if moved is not None and len(views) >= moved:
            view['points'][0, 0] += .05
        tracked(exp, view)
        exp.grasp_retry_due = 0.

    exp.controller, exp.grasp = None, Mock()
    with patch('cups.insertion_runtime.time.monotonic', side_effect=lambda: clock[0]), \
         patch.object(exp, 'begin_detection'), patch.object(exp, 'wait'), \
         patch.object(exp, 'next_grasp_observation', side_effect=next_view), \
         patch.object(exp, 'future', side_effect=lambda function, *args, status: generate(*args)):
        Experiment.plan_initial_grasps(exp)
    return order


def test_every_tube_gets_its_own_generations_until_each_has_a_grasp(experiment):
    exp = experiment
    with_two_tubes(exp)
    order = plan_with(exp, dict(tube_01=[False, True], tube_02=[False, False, False, True]))
    assert order == ['tube_01', 'tube_02', 'tube_01', 'tube_02', 'tube_02', 'tube_02']
    assert [grasp['object_name'] for grasp in exp.grasps] == ['tube_01', 'tube_02']
    np.testing.assert_allclose(exp.controller.weights, [.5, .5])


def test_steering_waits_for_the_last_tube_however_long_it_takes(experiment):
    exp = experiment
    with_two_tubes(exp)
    order = plan_with(exp, dict(tube_01=[True], tube_02=[False]*60+[True]))
    assert order == ['tube_01']+['tube_02']*61
    assert len(exp.grasps) == 2 and exp.attempt == 1


def test_a_tube_moved_while_the_others_are_tried_gets_a_new_grasp(experiment):
    exp = experiment
    with_two_tubes(exp)
    order = plan_with(exp, dict(tube_01=[True, True], tube_02=[False, False, True]), moved=2)
    assert order == ['tube_01', 'tube_02', 'tube_02', 'tube_02', 'tube_01']
    np.testing.assert_allclose(exp.grasps[0]['keypoint_world'], [.45, 0., .25])


def test_a_tube_out_of_sight_leaves_the_turn_to_the_other(experiment):
    exp = experiment
    with_two_tubes(exp)
    sample = deepcopy(exp.sample)
    assert exp.grasp_sample(sample)['names'] == ['tube_01']
    sample['points'][0] = np.nan
    assert exp.grasp_sample(sample)['names'] == ['tube_02']
    exp.found = {'tube_02': GRASPS[1]}
    assert exp.grasp_sample(sample) is None  # Wait for a view of the first one.


def test_graspnet_and_its_checks_see_one_tube_at_a_time(experiment):
    exp = experiment
    with_two_tubes(exp)
    exp.turn = 1
    exp.args.check = False
    exp.grasp, exp.camera = Mock(), Mock(manifest=dict(calibration_sha256='test'))
    depth = np.full((40, 40), .5, dtype=np.float32)
    arrays = dict(depth=depth, intrinsic=np.array([[100., 0., 20.], [0., 100., 20.], [0., 0., 1.]]),
                  T_base_camera=np.eye(4), rgb=np.zeros((40, 40, 3), np.uint8))
    masks = np.zeros((2, 40, 40), dtype=bool)
    masks[0, 10:20, 21:25], masks[1, 10:20, 30:34] = True, True
    frame = dict(frame_id=40, captured_at=101., arrays=arrays)
    sample = exp.grasp_sample(dict(frame=frame, points=np.array([[.01, -.03, .5], [.05, -.03, .5]]), masks=masks))
    exp.begin_detection(sample)
    _, payload, sent = exp.grasp.submit.call_args.args
    assert payload['ids'] == [10] and payload['object_names'] == ['tube_02'] and len(sent['masks']) == 1
    with patch('cups.kinematics.Validator'), \
         patch('cups.grasp_selection.select_grasps', return_value=['grasp']) as select:
        assert exp.prepare(sample, np.zeros((1, 17))) == ['grasp']
    assert select.call_args.args[3] == [10] and select.call_args.kwargs['object_names'] == ['tube_02']


def inserting(exp, tubes=2):
    """Bring a held tube into the insert stage; the arm follows every command."""
    if tubes == 2:
        with_two_tubes(exp)
        refresh(exp, GRASPS)
        exp.controller.phase = 'closing'
    now, pose = [100.5], [POSE.copy()]

    def tick(stick=(0., 0.), a=False, feedback=None):
        now[0] += .02
        with patch('cups.insertion_runtime.time.monotonic', return_value=now[0]):
            exp.result = exp.compute_target(dict(stick=np.array(stick), a_pressed=a, enabled=True),
                                            snapshot(now[0], pose[0]), feedback, .02)
        pose[0] = exp.result['pose'].copy()
        return exp.result

    done = dict(status='succeeded', error='')
    tick(feedback=done)
    while exp.insertion.core is None:
        tick(feedback=done)
    assert tick(a=True, feedback=done)['gripper'] is None and exp.release is None  # Only in the insert stage.

    def towards_cup():
        error = np.array(CUP['center'][:2])-exp.insertion.core.u
        return exp.insertion.core.table_mapping.T @ error/max(np.linalg.norm(error), 2e-4)

    while exp.insertion.core.alpha < .9:
        tick(towards_cup(), feedback=done)
    return tick, now, pose, towards_cup


def test_a_in_the_insert_stage_opens_the_gripper_and_the_program_goes_on(experiment):
    exp = experiment
    tick, now, pose, towards_cup = inserting(exp)
    assert exp.held == 'tube_01' and 'A opens the gripper' in exp.result['warning']
    result = tick(towards_cup(), a=True, feedback=dict(status='succeeded', error=''))
    assert result['gripper'] == dict(kind='open', width=.08) and result['phase'] == 'insert'
    released = np.array([exp.tubes['tube_01'][end] for end in ('tip', 'top')])
    # Hold still, send nothing again and ignore B until the hand is open.
    held = pose[0].copy()
    for _ in range(5):
        result = tick(-towards_cup(), a=True, feedback=dict(status='pending', error=''))
        assert result['gripper'] is None
        np.testing.assert_allclose(result['pose'], held)
    assert not exp.request_replan(snapshot(now[0], pose[0]), dict(status='pending', error=''))
    opened = dict(status='succeeded', error='')
    assert 'released; steer away' in tick(feedback=opened)['warning'] and exp.release == 'done'
    # The stick raises the hand again, while the tube stays drawn where it was let go.
    start = pose[0][2]
    while exp.result['phase'] == 'insert':
        assert tick(-towards_cup(), a=True, feedback=opened)['gripper'] is None
    assert pose[0][2] > start+.03
    exp.pose_history.append((now[0], pose[0].copy()))
    markers = dict(exp.display_state()['markers'])
    np.testing.assert_allclose([markers['tube_01 tip'], markers['tube_01 top']], released)
    # B goes on with the other tube only.
    with patch('cups.insertion_runtime.time.monotonic', return_value=now[0]):
        assert exp.request_replan(snapshot(now[0], pose[0]), opened)
    assert exp.names == ['tube_02'] and exp.ids == [10] and exp.weights == [1.] and exp.release is None
    state = exp.display_state()
    assert len(state['ids']) == len(state['points']) == 1
    tracked(exp, two_tube_sample(60, now[0]+.1))
    assert exp.grasp_sample(exp.sample)['names'] == ['tube_02']
    exp.install_grasps(exp.sample, deepcopy(GRASPS[1:]))
    events = [json.loads(line)['event'] for line in (exp.directory/'events.jsonl').read_text().splitlines()]
    assert events.count('release_requested') == events.count('release_finished') == 1


def test_a_gripper_that_did_not_open_can_be_asked_again(experiment):
    exp = experiment
    tick, now, pose, towards_cup = inserting(exp, tubes=1)
    tick(a=True, feedback=dict(status='succeeded', error=''))
    tick(feedback=dict(status='failed', error='blocked'))
    assert exp.release is None
    assert tick(a=True, feedback=dict(status='failed', error='blocked'))['gripper']['kind'] == 'open'
    with pytest.raises(RuntimeError, match='opening unconfirmed: no answer'):
        tick(feedback=dict(status='timeout', error='no answer'))


def test_the_only_tube_can_be_grasped_again_after_its_release(experiment):
    exp = experiment
    tick, now, pose, towards_cup = inserting(exp, tubes=1)
    opened = dict(status='succeeded', error='')
    tick(a=True, feedback=opened)
    tick(feedback=opened)
    with patch('cups.insertion_runtime.time.monotonic', return_value=now[0]):
        assert exp.request_replan(snapshot(now[0], pose[0]), opened)
    assert exp.names == ['tube_01'] and exp.tubes['tube_01']['source'] == 'released_by_operator'
    assert 'ends_in_ee_m' not in exp.tubes['tube_01']


POT = dict(tip=[.52, 0., .10], top=[.52, 0., .20], ahead=[.62, 0., .10], grip=[.4, 0., .08], length_m=.1)
MUG = dict(CUP, center=[.6, .15, .10], floor_z=.03)
SECOND_MUG = dict(CUP, center=[.6, -.15, .12], floor_z=.03)


def with_a_pot(exp):
    """The same scene, but the plan pours from a pot held by its handle."""
    exp.roles.update(stages=['pick', 'pour'], tubes=[dict(
        object_name='vessel_01', mask_id=10, weight=1., grasp_keypoint_id=2, axis_from_keypoint_id=1,
        axis_toward_tip_keypoint_id=0, tip_keypoint_id=0, top_keypoint_id=1, back_keypoint_id=2)])
    exp.roles['cups'].append(dict(object_name='cup_02', mask_id=30, mouth_keypoint_ids=[7], weight=1.))
    exp.plan_stages, exp.names = ['pick', 'pour'], ['vessel_01']
    exp.tubes, exp.tube_views, exp.cup_tracks = {}, {}, {}
    exp.controller.grasps[0]['object_name'] = exp.grasps[0]['object_name'] = 'vessel_01'
    for i in range(5):
        sample = bound_sample(20+i, 99.+.1*i, tube=POT, cup=MUG)
        sample['shapes']['cups']['30'] = deepcopy(SECOND_MUG)
        tracked(exp, sample)
    with patch.object(Experiment, 'plan_initial_grasps'):
        exp.plan_initial_grasps()


def test_worker_measures_the_spout_direction_and_handle_of_a_vessel(experiment):
    with_a_pot(experiment)
    assert experiment.measured_shapes() == dict(
        tubes=[dict(mask_id=10, vessel_ids=[0, 2, 2])], cup_mask_ids=[20, 30])


def test_whole_pour_from_closing_to_the_cup_and_back(experiment):
    exp = experiment
    with_a_pot(exp)
    # The hand closes a little beside the handle: closing brings the pot along.
    closure = np.array([.4, .01, .08, 0., 0., 0., 1.])
    result, now, phases = close_gripper(exp, closure), 100., []
    exp.pad.gate = Mock()
    spout = exp.insertion.held_endpoints(closure)
    np.testing.assert_allclose(spout, np.add([POT['tip'], POT['top'], POT['ahead']], [0., .01, 0.]), atol=1e-9)

    def tick(stick, a=False):
        nonlocal result, now
        now += .02
        with patch('cups.insertion_runtime.time.monotonic', return_value=now):
            result = exp.compute_target(dict(input_state(), stick=stick, a_pressed=a),
                                        snapshot(now, result['pose']), None, .02)
        exp.result = result
        if not phases or phases[-1] != result['phase']:
            phases.append(result['phase'])

    while exp.insertion.core is None:
        tick(np.zeros(2))
    height = SECOND_MUG['center'][2]+.05+POT['length_m']  # The bottom clears the highest rim.
    for goal, poured in ((MUG['center'][:2], True), ([.5, 0.], False), (SECOND_MUG['center'][:2], True)):
        while np.linalg.norm(goal-exp.insertion.core.u) > 3e-4:
            error = goal-exp.insertion.core.u
            tick(exp.insertion.core.table_mapping.T @ error/max(np.linalg.norm(error), .01*.02))
        tip, top, ahead = exp.insertion.held_endpoints(result['pose'])
        assert tip[2] == pytest.approx(height, abs=1e-3)
        tilt = np.degrees(np.arccos((top-tip)[2]/.1))
        assert tilt == pytest.approx(94. if poured else 0., abs=.5)
        if poured:
            np.testing.assert_allclose(tip[:2], goal, atol=1e-3)
            assert (ahead-tip)[2] < -.099  # The spout points down.
    assert phases == ['lift', 'transit', 'pour', 'transit', 'pour'] or phases == [
        'lift', 'upright', 'transit', 'pour', 'transit', 'pour']
    exp.pose_history.append((now, np.array(result['pose'])))
    state = exp.display_state()
    assert state['selected'] == 1 and 'Pouring into cup_02' in state['status']
    assert 'vessel_01 spout' in dict(state['markers'])
    exp.robot.gripper_start.assert_not_called()
    # As in the insert stage, A opens the hand.
    tick(np.zeros(2), a=True)
    assert result['gripper'] == dict(kind='open', width=.08) and result['phase'] == 'pour'


def test_handle_grasps_are_rated_by_the_whole_pour(experiment):
    exp = experiment
    assert exp.grasp_rules(dict(names=['tube_01']), snapshot()) == (None, {})
    with_a_pot(exp)
    rate, options = exp.grasp_rules(dict(names=['vessel_01']), snapshot())
    assert options == dict(max_distance_m=.04)
    with patch('cups.insertion_runtime.pour_margin', return_value=.3) as margin:
        assert rate(POSE, np.arange(7.)) == .3
    joints, pose, _, spout, ahead, height, mouths = margin.call_args.args[:7]
    np.testing.assert_allclose(joints, [0., 1., 0., 3., 4., 5., 6.])  # Joint 3 stays where the arm has it.
    np.testing.assert_allclose([spout, ahead], [POT['tip'], POT['ahead']])
    assert height == pytest.approx(SECOND_MUG['center'][2]+.05+POT['length_m'])
    np.testing.assert_allclose(mouths, [MUG['center'], SECOND_MUG['center']])
