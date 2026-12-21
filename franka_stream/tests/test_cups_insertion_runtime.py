"""Offline integration of VLM stages, grasp actions and visual insertion handoff."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from cups.control import Controller
from cups.insertion_runtime import InsertionExperiment
from cups.run import Experiment


POSE = np.array([.4, 0., .25, 0., 0., 0., 1.])


def snapshot(stamp=100., pose=None):
    # No width/contact/object-identity evidence is needed to judge the grasp.
    return dict(pose=POSE.copy() if pose is None else np.asarray(pose).copy(),
                age=.001, received_at=stamp)


def input_state():
    # No LB field and no new A; this must suffice after a finished grasp action.
    return dict(stick=np.zeros(2), a_pressed=False, enabled=True)


def bound_sample(frame_id=10, captured_at=99.):
    points = np.array([[.4, 0., .25], [.4, 0., .35], [.4, 0., .15],
                       [.595, .1, .20], [.55, .145, .20], [.505, .1, .20],
                       [.55, .055, .20], [.55, .1, .10]])
    arrays = dict(depth=np.ones((2, 2)), intrinsic=np.eye(3), T_base_camera=np.eye(4),
                  rgb=np.zeros((2, 2, 3), dtype=np.uint8))
    frame = dict(frame_id=frame_id, captured_at=captured_at, arrays=arrays)
    return dict(frame=frame, points=points.copy(), raw_points=points.copy(),
                masks=np.ones((len(points), 2, 2), dtype=bool))


@pytest.fixture
def experiment(tmp_path):
    args = SimpleNamespace(session=str(tmp_path), live=True, headless=True,
                           bounds_min=[0., -.7, .02], bounds_max=[.85, .7, .9],
                           task="抓住黑色管子并插入杯子", insertion_speed=.01)
    exp = InsertionExperiment(args)
    exp.ids, exp.names, exp.weights = [2], ['tube_01'], [1.]
    exp.tracking_ids = [2, 1, 0, 3, 4, 5, 6, 7]
    exp.roles = dict(stages=['pick', 'insert'], plan=dict(status='ok', stages=[], note='mock compiled plan'),
                     tube=dict(mask_id=10, grasp_keypoint_id=2, axis_from_keypoint_id=1,
                               axis_toward_tip_keypoint_id=0, tip_keypoint_id=0, top_keypoint_id=1),
                     cups=[dict(object_name='cup_01', mask_id=20, mouth_keypoint_ids=[3, 4, 5, 6],
                                floor_keypoint_ids=[7], weight=1.)],
                     ids=exp.tracking_ids.copy(), mask_ids=[10, 10, 10, 20, 20, 20, 20, 20])
    exp.plan_stages = ['pick', 'insert']
    exp.full_sample = bound_sample()
    exp.sample = dict(frame=exp.full_sample['frame'], points=exp.full_sample['points'][:1],
                      masks=exp.full_sample['masks'][:1])
    exp.grasps = [dict(keypoint_index=2, pregrasp_pose_world=[.33, 0., .25, 0., 0., 0., 1.],
                       close_pose_world=POSE.tolist(), width_m=.03)]
    exp.controller = Controller(exp.grasps, exp.weights, [1., 0., 0.])
    exp.controller.hold_pose = POSE.copy()
    exp.controller.phase = 'closing'
    exp.handle = object()
    exp.geometry = dict(tube_radius_m=.004, tube_length_m=.2, cup_inner_depths_m=[.1])
    exp.robot, exp.pad = Mock(), Mock()
    exp.robot.snapshot.return_value = snapshot()
    exp.future = Mock(side_effect=AssertionError('Unexpected model or worker call'))
    yield exp
    exp.close()


def insertion_stub():
    return SimpleNamespace(core=SimpleNamespace(phase='transit', tip_command=None),
        step=Mock(return_value=dict(pose=POSE.copy(), phase='transit', gripper=None,
                                    selected=0, confidence=np.array([1.]))))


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


def test_initial_visible_floor_cache_keeps_absolute_measurement_and_original_frame(experiment):
    exp = experiment
    exp.full_sample['raw_points'][-1] = [.557, .103, .10]
    # A configured depth cannot replace an actual observation or its provenance.
    exp.geometry_overrides = dict(cup_inner_depths_m=[.17], observed_floor_cache={
        'cup_01': dict(xyz=[0., 0., 0.], rim=[0., 0., .17], frame=999, captured_at=999.)})
    with patch.object(Experiment, 'plan_initial_grasps') as original, \
         patch('cups.insertion_geometry.estimate_tube_geometry', side_effect=AssertionError('No dimension preflight')):
        exp.plan_initial_grasps()
    original.assert_called_once_with()
    cache = exp.geometry['observed_floor_cache']['cup_01']
    np.testing.assert_allclose(cache['xyz'], [.557, .103, .10])
    np.testing.assert_allclose(cache['rim'], [.55, .10, .20])
    assert cache['frame'] == 10 and cache['captured_at'] == 99.
    assert cache['source_keypoint_ids'] == [7] and cache['semantic_role_verified'] is False
    record = json.loads((exp.directory/'initial-insertion-geometry.json').read_text())
    assert record['geometry']['observed_floor_cache'] == exp.geometry['observed_floor_cache']
    assert record['physical_accuracy_verified'] is False
    exp.robot.gripper_start.assert_not_called()


def test_uneven_mouth_and_unusual_floor_height_do_not_block_grasp_planning(experiment):
    exp = experiment
    exp.full_sample['raw_points'][3:7, 2] = [.021, .021, .062, .062]
    exp.full_sample['raw_points'][-1] = [.61, .11, .07]
    with patch.object(Experiment, 'plan_initial_grasps') as original, \
         patch('cups.insertion_geometry.estimate_tube_geometry',
               side_effect=AssertionError('No shape certification')):
        exp.plan_initial_grasps()
    original.assert_called_once_with()
    cache = exp.geometry['observed_floor_cache']['cup_01']
    np.testing.assert_allclose(cache['xyz'], [.61, .11, .07])
    np.testing.assert_allclose(cache['rim'], [.55, .10, .0415])
    record = json.loads((exp.directory/'initial-insertion-geometry.json').read_text())
    assert record['source'] == 'functional_keypoint_estimate'
    exp.future.assert_not_called()


@pytest.mark.parametrize('status', ['succeeded', 'failed'])
def test_terminal_grasp_starts_handoff_without_second_a_lb_or_grasp_classification(experiment, status):
    exp = experiment
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.):
        result = exp.compute_target(input_state(), snapshot(), dict(status=status, error=''), .02)
    assert result['phase'] == 'insertion_prepare'
    assert exp.stage == 'insertion_prepare' and exp.insertion_requested_at == 100.
    np.testing.assert_array_equal(result['pose'], POSE)
    assert result['gripper'] is None and exp.insertion is None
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
    ('insertion_prepare', 'insertion_prepare'), ('carry', 'transit'), ('carry', 'insert'), ('carry', 'withdraw')])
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


def start_handoff(exp):
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.):
        exp.compute_target(input_state(), snapshot(), dict(status='succeeded', error=''), .02)
    assert exp.stage == 'insertion_prepare'


def observe_for_handoff(exp, frame_id, captured, now=None, paired=None, measured=None):
    exp.full_sample = bound_sample(frame_id, captured)
    exp.pose_history.append((captured if paired is None else paired, POSE.copy()))
    with patch('cups.insertion_runtime.time.monotonic', return_value=captured+.02 if now is None else now):
        exp._prepare_insertion(snapshot(captured+.02, pose=measured))


def test_handoff_uses_one_new_paired_frame_without_geometry_stability_gate(experiment):
    exp = experiment
    start_handoff(exp)
    control = insertion_stub()
    with patch('cups.insertion_runtime.InsertionControl', return_value=control) as factory:
        observe_for_handoff(exp, 11, 100.1)
    assert exp.stage == 'carry' and exp.handoff_count == 1
    factory.assert_called_once()
    scene = factory.call_args.args[0]
    np.testing.assert_array_equal(scene['tcp_pose'], POSE)
    assert scene['frame_id'] == 11 and scene['captured_at'] == 100.1
    assert scene['paired_robot_received_at'] == 100.1
    assert scene['handoff_trigger'] == 'gripper_action_finished_no_grasp_classification'
    assert not scene['physical_grasp_validated'] and not scene['requires_lb']
    exp.robot.gripper_start.assert_not_called()


@pytest.mark.parametrize('kind', ['before_close', 'stale', 'future', 'unpaired', 'moving'])
def test_unusable_frame_or_robot_pair_is_not_used_for_handoff(experiment, kind):
    exp = experiment
    start_handoff(exp)
    with patch('cups.insertion_runtime.InsertionControl') as factory:
        for i in range(3):
            captured = 100.1 + .1*i
            if kind == 'before_close':
                observe_for_handoff(exp, 11+i, 99.9, now=100.1)
            elif kind == 'stale':
                observe_for_handoff(exp, 11+i, captured, now=captured+1.01)
            elif kind == 'future':
                observe_for_handoff(exp, 11+i, captured, now=captured-.01)
            elif kind == 'unpaired':
                exp.pose_history.clear()
                observe_for_handoff(exp, 11+i, captured, paired=captured+.08)
            elif kind == 'moving':
                shifted = POSE.copy()
                shifted[0] += .004
                observe_for_handoff(exp, 11+i, captured, measured=shifted)
    factory.assert_not_called()
    assert exp.stage == 'insertion_prepare' and exp.handoff_count == 0


def test_out_of_order_repeated_frame_does_not_restart_completed_handoff(experiment):
    exp = experiment
    start_handoff(exp)
    with patch('cups.insertion_runtime.InsertionControl', return_value=insertion_stub()) as factory:
        observe_for_handoff(exp, 11, 100.1)
        observe_for_handoff(exp, 12, 100.2)
        observe_for_handoff(exp, 11, 100.1, now=100.3)
    factory.assert_called_once()
    assert exp.stage == 'carry' and exp.handoff_count == 1


def test_different_ids_with_repeated_capture_stamp_do_not_repeat_handoff(experiment):
    exp = experiment
    start_handoff(exp)
    with patch('cups.insertion_runtime.InsertionControl', return_value=insertion_stub()) as factory:
        for frame_id in (11, 12, 13):
            observe_for_handoff(exp, frame_id, 100.1)
    factory.assert_called_once()
    assert exp.stage == 'carry' and exp.handoff_count == 1


def test_handoff_waits_when_no_measured_pose_is_available(experiment):
    exp = experiment
    start_handoff(exp)
    exp.pose_history.clear()
    exp.full_sample = bound_sample(11, 100.1)
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.12), \
         patch('cups.insertion_runtime.InsertionControl') as factory:
        exp._prepare_insertion(snapshot(100.12))
    factory.assert_not_called()
    assert exp.stage == 'insertion_prepare'


def test_vision_payload_and_raw_geometry_stay_bound_to_exact_frame_and_ids(experiment):
    exp = experiment
    full = bound_sample()
    reply = dict(payload=dict(frame_id=10, captured_at=99., ids=exp.tracking_ids.copy()),
                 arrays=dict(points=full['points'].copy(), raw_points=full['raw_points'].copy(),
                             masks=full['masks'].copy()))
    tube_only = exp.bind_observation(full['frame'], reply)
    np.testing.assert_array_equal(tube_only['points'], full['points'][:1])
    np.testing.assert_array_equal(exp.full_sample['raw_points'], full['raw_points'])
    assert len(tube_only['masks']) == 1 and len(exp.full_sample['masks']) == len(exp.tracking_ids)
    bad = deepcopy(reply)
    bad['payload']['captured_at'] += .1
    with pytest.raises(ValueError, match='different frame'):
        exp.bind_observation(full['frame'], bad)
    bad = deepcopy(reply)
    bad['arrays']['raw_points'] = np.zeros((1, 3))
    with pytest.raises(ValueError, match='raw keypoints'):
        exp.bind_observation(full['frame'], bad)


def test_carry_forwards_only_new_frame_with_nearest_measured_pose_and_no_a(experiment):
    exp = experiment
    exp.stage = 'carry'
    exp.insertion = insertion_stub()
    exp.last_target_frame = None
    exp.full_sample = bound_sample(11, 100.1)
    exp.pose_history.extend([(100.05, POSE.copy()), (100.105, POSE.copy())])
    with patch('cups.insertion_runtime.time.monotonic', return_value=100.12):
        first = exp.compute_target(input_state(), snapshot(100.12), None, .02)
        second = exp.compute_target(input_state(), snapshot(100.13), None, .02)
    calls = exp.insertion.step.call_args_list
    assert calls[0].kwargs['frame_metadata']['frame_id'] == 11
    assert calls[0].kwargs['frame_metadata']['paired_robot_received_at'] == 100.105
    assert not calls[1].kwargs
    assert first['gripper'] is None and second['gripper'] is None
    exp.future.assert_not_called()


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
