"""B refreshes perception without releasing the hand or executing a capture."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cups.control import Controller
from cups.input import InputGate
from cups.run import Experiment


@pytest.fixture
def experiment(tmp_path):
    args = SimpleNamespace(session=str(tmp_path), live=True, headless=True,
                           bounds_min=[0., -.7, .02], bounds_max=[.85, .7, .9])
    exp = Experiment(args)
    exp.ids, exp.names, exp.weights = [7], ['cylinder_01'], [1.]
    exp.grasps = [dict(keypoint_index=7, pregrasp_pose_world=[.3, 0, .3, 0, 0, 0, 1],
                       close_pose_world=[.37, 0, .3, 0, 0, 0, 1], width_m=.03)]
    exp.controller = Controller(exp.grasps, exp.weights, [1, 0, 0])
    exp.controller.phase = 'grasp_complete'
    exp.sample = dict(frame=dict(frame_id=4, captured_at=1., arrays=dict(T_base_camera=np.eye(4))))
    exp.robot, exp.pad = Mock(), Mock()
    exp.pad.gate = InputGate()
    exp.handle = object()
    yield exp
    exp.close()


def snapshot():
    return dict(pose=np.array([.37, 0., .3, 0., 0., 0., 1.]))


@pytest.mark.parametrize('status', ['succeeded', 'failed'])
def test_terminal_grasp_can_refresh_without_classifying_empty_or_sending_actions(experiment, status):
    exp = experiment
    exp.pad.gate.update([0, 0], False, False)
    old_grasps = deepcopy(exp.grasps)
    measured = snapshot()
    assert exp.request_replan(measured, dict(status=status, error=''))
    np.testing.assert_array_equal(exp.replan_hold_pose, measured['pose'])
    measured['pose'][0] = 99.
    assert exp.replan_hold_pose[0] == .37
    assert exp.controller.phase == 'replanning' and exp.grasps == []
    assert not exp.request_replan(snapshot(), dict(status=status, error=''))
    fresh = deepcopy(exp.sample)
    fresh['frame'].update(frame_id=5, captured_at=exp.replan_requested_at+.1)
    exp.install_grasps(fresh, old_grasps)
    assert exp.controller.phase == 'approach' and not exp.controller._needs_open
    assert exp.replan_requested_at is None and exp.handle is None
    blocked = exp.pad.gate.update([1., 0.], False, True)
    assert not blocked['enabled'] and not blocked['a_pressed']
    assert not exp.pad.gate.update([0., 0.], False, True)['a_pressed']
    exp.pad.gate.update([0., 0.], False, False)
    assert exp.pad.gate.update([0., 0.], False, True)['a_pressed']
    exp.robot.send_pose.assert_not_called()
    exp.robot.gripper_start.assert_not_called()
    exp.robot.gripper_cancel.assert_not_called()


@pytest.mark.parametrize('phase', ['advancing', 'closing', 'initial_opening', 'waiting_cancel', 'fault'])
def test_b_during_capture_or_fault_is_not_queued(experiment, phase):
    exp = experiment
    exp.controller.phase = phase
    assert not exp.request_replan(snapshot(), dict(status='succeeded', error=''))
    assert exp.replan_requested_at is None and exp.controller.phase == phase
    exp.robot.gripper_start.assert_not_called()


@pytest.mark.parametrize('feedback', [None, {'status': 'pending'}, {'status': 'timeout'},
    {'status': 'error', 'error': 'lost'}, {'status': 'failed', 'error': 'lost'}])
def test_b_cannot_bypass_unfinished_or_failed_transport(experiment, feedback):
    assert not experiment.request_replan(snapshot(), feedback)
    assert experiment.replan_requested_at is None


@pytest.mark.parametrize('change', ['old_time', 'old_id', 'wrong_key'])
def test_refresh_rejects_pre_button_frame_and_changed_identity(experiment, change):
    exp = experiment
    grasps = deepcopy(exp.grasps)
    assert exp.request_replan(snapshot(), dict(status='failed', error=''))
    frame = deepcopy(exp.sample)
    frame['frame'].update(frame_id=5, captured_at=exp.replan_requested_at+.1)
    if change == 'old_time':
        frame['frame']['captured_at'] = exp.replan_requested_at
    elif change == 'old_id':
        frame['frame']['frame_id'] = 4
    else:
        grasps[0]['keypoint_index'] = 99
    with pytest.raises((RuntimeError, ValueError)):
        exp.install_grasps(frame, grasps)
    assert exp.controller.phase == 'replanning'
    exp.robot.gripper_start.assert_not_called()
