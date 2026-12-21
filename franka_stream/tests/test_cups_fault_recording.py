"""Fault evidence from the actual runner, with no ROS or physical devices."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cups.robot import RobotStateError, ControllerStatusError
from cups.run import Experiment, main


class FaultRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        args = argparse.Namespace(session=self.temp.name, calibration='unused', device='unused',
            api_config=None, live=True, check=False, headless=True,
            bounds_min=[0., -.7, .02], bounds_max=[.85, .7, .9])
        self.experiment = Experiment(args)
        self.addCleanup(self.experiment.close)
        self.pose = np.array([.4, -.2, .3, 0., 0., 0., 1.])
        self.snapshot = dict(age=.001, pose=self.pose.copy(), q=np.zeros(7), dq=np.zeros(7),
                             robot_mode=2, errors=[], received_at=10.)
        self.state = dict(stick=np.array([.1, 0.]), raw=np.array([.19, 0.]),
                          enabled=True, a_pressed=False, lb=False, reset=False)
        self.experiment.pad = Mock(read=Mock(return_value=self.state))
        self.experiment.robot = Mock(snapshot=Mock(return_value=self.snapshot))
        self.experiment.robot.check_controller.return_value = dict(state='active', age_s=.01)
        self.experiment.camera = Mock()
        # Future sample avoids invoking tracking in these focused tests.
        frame = dict(frame_id=1, captured_at=float('inf'))
        self.experiment.camera.latest.return_value = frame
        self.experiment.sample = dict(frame=frame)
        result = dict(pose=self.pose.copy(), phase='approach', gripper=None,
                      selected=0, event=None, error=None)
        self.experiment.controller = SimpleNamespace(phase='approach',
            core=SimpleNamespace(capture_route=SimpleNamespace(stage='xy')),
            step=Mock(return_value=result))
        self.file = Path(self.temp.name)/'fault.json'

    def fail_loop(self, error_type):
        with patch('cups.run.time.sleep'), self.assertRaises(error_type) as caught:
            self.experiment.loop()
        self.experiment.remember_failure(caught.exception)
        self.assertFalse(self.file.exists())
        return caught.exception

    def report(self):
        self.experiment.close()
        return json.loads(self.file.read_text())

    def test_send_failure_preserves_exact_state_and_counts_publish_returns(self):
        fault = dict(self.snapshot, robot_mode=4, errors=['joint_velocity_violation'],
                     dq=np.ones(7), received_at=10.01)
        self.experiment.robot.send_pose.side_effect = [None, RobotStateError(fault, ('robot_errors',))]
        self.fail_loop(RobotStateError)
        # Diagnostic I/O must begin only after close has cancelled active actions.
        from cups.ipc import atomic_json
        def write_after_close(*args):
            self.experiment.robot.close.assert_called_once()
            atomic_json(*args)
        with patch('cups.run.atomic_json', side_effect=write_after_close):
            report = self.report()
        self.assertEqual(report['target_attempt_count'], 2)
        self.assertEqual(report['target_publish_count'], 1)
        self.assertEqual(report['stick_speed_m_s'], .01)
        self.assertEqual(report['capture_speed_m_s'], .01)
        self.assertEqual(report['capture_turn_speed_rad_s'], .3)
        self.assertEqual(report['robot_snapshot']['robot_mode'], 4)
        self.assertEqual(report['latest_loop_snapshot']['robot_mode'], 2)
        self.assertEqual(report['robot_snapshot_source'], 'exception.robot_snapshot')
        self.assertEqual(report['history'][-1]['location'], 'publish_target')
        self.assertEqual(report['history'][-1]['route_stage'], 'xy')
        np.testing.assert_array_equal(report['last_published_target'], self.pose)
        events = [json.loads(line) for line in (Path(self.temp.name)/'events.jsonl').read_text().splitlines()]
        self.assertEqual(events[-1]['fault_file'], 'fault.json')

    def test_stale_preview_still_stops_before_sending_any_command(self):
        self.experiment.args.live = False
        self.snapshot['age'] = .21
        error = self.fail_loop(RobotStateError)
        self.assertEqual(error.reasons, ('state_stale',))
        report = self.report()
        self.assertEqual(report['target_attempt_count'], 0)
        self.assertEqual(report['robot_snapshot']['age'], .21)
        self.experiment.robot.send_pose.assert_not_called()
        self.experiment.controller.step.assert_not_called()

    def test_fresh_faulted_robot_is_still_observable_in_preview(self):
        self.experiment.args.live = False
        self.snapshot.update(robot_mode=4, errors=['joint_velocity_violation'])
        self.experiment.pad.read.side_effect = [self.state, OSError('test input ended')]
        self.fail_loop(OSError)
        self.experiment.controller.step.assert_called_once()
        self.experiment.robot.send_pose.assert_not_called()
        self.experiment.robot.gripper_start.assert_not_called()
        self.experiment.robot.check_controller.assert_not_called()
        self.assertEqual(self.report()['target_publish_count'], 0)

    def test_inactive_controller_stops_before_intent_update_and_target_attempt(self):
        def inactive(state=None):
            raise ControllerStatusError('Controller cartesian_stream_controller is inactive', state)
        self.experiment.robot.check_controller.side_effect = inactive
        self.fail_loop(ControllerStatusError)
        self.experiment.controller.step.assert_not_called()
        self.experiment.robot.send_pose.assert_not_called()
        self.experiment.robot.gripper_start.assert_not_called()
        report = self.report()
        self.assertIn('inactive', report['controller_error'])
        self.assertEqual(report['robot_state_reasons'], [])
        self.assertEqual(report['robot_snapshot']['robot_mode'], 2)
        self.assertEqual(report['history'][-1]['location'], 'check_controller')
        self.assertEqual(report['target_attempt_count'], 0)

    def test_inactive_controller_interrupts_initialization_wait_without_polling_worker(self):
        self.experiment.robot.check_controller.side_effect = ControllerStatusError('controller inactive')
        poll = Mock(return_value={'ready': True})
        with self.assertRaises(ControllerStatusError):
            self.experiment.wait(poll, 'Waiting for test worker')
        poll.assert_not_called()
        self.experiment.robot.send_pose.assert_not_called()
        self.experiment.robot.gripper_start.assert_not_called()

    def test_camera_error_does_not_claim_loop_sample_is_exact_error_sample(self):
        self.experiment.camera.latest.side_effect = RuntimeError('camera disconnected')
        self.fail_loop(RuntimeError)
        report = self.report()
        self.assertIsNone(report['robot_snapshot'])
        self.assertEqual(report['latest_loop_snapshot']['robot_mode'], 2)
        self.assertEqual(report['history'][-1]['location'], 'read_camera')
        self.experiment.robot.send_pose.assert_not_called()

    def test_startup_failure_can_be_saved_without_loop_history(self):
        self.experiment.remember_failure(RuntimeError('No full FrankaRobotState'))
        report = self.report()
        self.assertEqual(report['history'], [])
        self.assertEqual(report['target_publish_count'], 0)
        self.assertIsNone(report['robot_snapshot'])

    def test_initialization_stop_reports_wait_stage_and_no_publications(self):
        self.experiment.started_at = 10.
        self.experiment.controller = None
        self.experiment.robot.check_controller.side_effect = ControllerStatusError('controller inactive')
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch('cups.run.time.monotonic', return_value=12.):
            with self.assertRaises(ControllerStatusError) as caught:
                self.experiment.wait(Mock(), 'Checking FR3 endpoint IK')
            self.experiment.remember_failure(caught.exception)
            report = self.report()
        self.assertEqual(report['elapsed_s'], 2.)
        self.assertEqual(report['execution_stage'], 'initialization')
        self.assertEqual(report['failure_location'], 'wait/check_controller')
        self.assertIsNone(report['failure_phase'])
        self.assertIsNone(report['since_first_target_publish_s'])
        self.assertIn('+2.00s', out.getvalue())
        self.assertIn('status=Checking FR3 endpoint IK', err.getvalue())
        self.assertIn('targets_published=0 (no pose publications returned)', err.getvalue())
        self.assertIn('Controller failure: controller inactive', err.getvalue())

    def test_loop_milestones_are_once_and_do_not_claim_physical_execution(self):
        self.experiment.pad.read.side_effect = [self.state, self.state, self.state, OSError('input ended')]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.fail_loop(OSError)
            report = self.report()
        self.assertEqual(report['execution_stage'], 'control_loop')
        self.assertEqual(report['failure_location'], 'read_input')
        self.assertEqual(report['target_publish_count'], 3)
        self.assertGreaterEqual(report['control_loop_elapsed_s'], report['since_first_target_publish_s'])
        self.assertEqual(out.getvalue().count('LIVE control loop entered'), 1)
        self.assertEqual(out.getvalue().count('First pose publication returned'), 1)
        self.assertEqual(out.getvalue().count('Phase: preparing -> approach'), 1)
        self.assertIn('robot execution is not confirmed', out.getvalue())
        self.assertIn('targets_published=3', err.getvalue())
        events = [json.loads(line) for line in (Path(self.temp.name)/'events.jsonl').read_text().splitlines()]
        first = next(e for e in events if e['event'] == 'first_target_published')
        self.assertEqual(first['publication_semantics'], report['publication_semantics'])

    def test_stop_keeps_exact_guard_errors_separate_from_controller_status(self):
        exact = dict(self.snapshot, errors=['cartesian_motion_generator_joint_velocity_discontinuity'])
        self.experiment.robot.send_pose.side_effect = RobotStateError(exact, ('robot_errors',))
        err = io.StringIO()
        with redirect_stderr(err):
            self.fail_loop(RobotStateError)
            report = self.report()
        self.assertEqual(report['target_attempt_count'], 1)
        self.assertEqual(report['target_publish_count'], 0)
        self.assertIsNone(report['controller_error'])
        self.assertIsNone(report['since_first_target_publish_s'])
        self.assertIn('Robot guard sample:', err.getvalue())
        self.assertIn('cartesian_motion_generator_joint_velocity_discontinuity', err.getvalue())
        self.assertNotIn('Controller failure:', err.getvalue())

    def test_cleanup_and_diagnostic_write_failure_do_not_skip_other_cleanup(self):
        self.experiment.remember_failure(RuntimeError('original failure'))
        self.experiment.robot.close.side_effect = RuntimeError('close failed')
        with patch('cups.run.atomic_json', side_effect=OSError('disk full')):
            self.experiment.close()
        self.experiment.pad.close.assert_called_once()
        self.experiment.camera.close.assert_called_once()
        self.assertTrue(self.experiment.events.closed)
        self.assertEqual(str(self.experiment.failure[0]), 'original failure')

    def test_main_defers_failure_recording_and_still_closes(self):
        with patch('cups.run.Experiment') as factory, patch('cups.run.signal.signal'):
            fault = RuntimeError('original failure')
            factory.return_value.loop.side_effect = fault
            code = main(['--session', self.temp.name, '--calibration', 'unused'])
            self.assertEqual(code, 1)
            factory.return_value.remember_failure.assert_called_once_with(fault)
            factory.return_value.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
