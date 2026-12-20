"""Retry boundaries: only candidate infeasibility is recoverable."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cups.grasp_selection import NoFeasibleGraspError
from cups.ipc import WorkerError
from cups.run import Experiment


class GraspRetryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.experiment = Experiment(argparse.Namespace(
            session=self.directory.name, calibration='unused', device='unused', api_config=None,
            live=False, check=False, headless=True, bounds_min=[0, -.7, .02], bounds_max=[.85, .7, .9]))
        self.addCleanup(self.experiment.close)
        self.experiment.ids, self.experiment.names, self.experiment.weights = [7], ['cup'], [1.]
        self.counter = 0
        self.experiment.sample = self.sample(self.frame())
        self.experiment.camera = Mock(latest=Mock(side_effect=self.frame))
        self.experiment.robot = Mock(snapshot=Mock(return_value={'age': 0.}))
        self.experiment.pad = Mock(read=Mock(return_value={'enabled': False}))
        self.experiment.show = Mock()

    def frame(self):
        self.counter += 1
        return dict(frame_id=self.counter, captured_at=time.monotonic(),
                    arrays={'depth': np.ones((2, 2), dtype=float)})

    @staticmethod
    def sample(frame):
        return dict(frame=frame, points=np.ones((1, 3)), masks=np.ones((1, 2, 2), dtype=bool))

    def record_failure(self):
        self.experiment.schedule_grasp_retry(self.experiment.sample, NoFeasibleGraspError('no cup rows'), 'selection')

    def test_retry_requires_delay_and_both_new_frame_id_and_post_failure_capture(self):
        experiment = self.experiment
        self.record_failure()
        failed = experiment.sample['frame']
        fresh = self.sample(self.frame())
        fresh['frame']['captured_at'] = experiment.grasp_retry_due + .1
        with patch('cups.run.time.monotonic', return_value=experiment.grasp_retry_due - .01):
            self.assertFalse(experiment.grasp_retry_ready(fresh))
        with patch('cups.run.time.monotonic', return_value=experiment.grasp_retry_due + .2):
            self.assertTrue(experiment.grasp_retry_ready(fresh))
            fresh['frame']['frame_id'] = failed['frame_id']
            self.assertFalse(experiment.grasp_retry_ready(fresh))
            fresh['frame']['frame_id'] += 1
            fresh['frame']['captured_at'] = experiment.grasp_retry_after
            self.assertFalse(experiment.grasp_retry_ready(fresh))
            fresh['frame']['captured_at'] += .1
            fresh['points'][:] = np.nan
            self.assertFalse(experiment.grasp_retry_ready(fresh))
        event = json.loads((Path(self.directory.name)/'events.jsonl').read_text().splitlines()[-1])
        self.assertEqual(event['event'], 'grasp_retry_scheduled')
        self.assertEqual(event['reason'], 'no cup rows')

    def test_invalid_track_waits_for_another_frame_without_new_semantics_or_detection(self):
        seen = []

        def track(client, op, payload, arrays, status):
            self.assertIs(client, self.experiment.vision)
            self.assertEqual(op, 'track')
            seen.append(payload.copy())
            points = np.ones((1, 3)) if len(seen) == 3 else np.full((1, 3), np.nan)
            return dict(payload=dict(payload, ids=[7]),
                        arrays=dict(points=points, masks=np.ones((1, 2, 2), dtype=bool)))

        with patch.object(self.experiment, 'exchange', side_effect=track):
            sample = self.experiment.next_grasp_observation()
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(a['frame_id'] < b['frame_id'] and a['captured_at'] < b['captured_at']
                            for a, b in zip(seen, seen[1:])))
        self.assertEqual(sample['frame']['frame_id'], seen[-1]['frame_id'])
        self.assertEqual(self.experiment.detection_count, 0)
        self.assertEqual(self.experiment.ids, [7])
        self.assertEqual(self.experiment.weights, [1.])

    def test_stale_camera_and_robot_stop_wait_for_new_observation(self):
        old = dict(self.frame(), captured_at=time.monotonic()-2.)
        self.experiment.camera.latest.side_effect = None
        for frame in (None, old):
            self.experiment.camera.latest.return_value = frame
            with self.assertRaisesRegex(RuntimeError, 'D405 stream is stale'):
                self.experiment.next_grasp_observation()
        self.experiment.camera.latest.side_effect = self.frame
        self.experiment.robot.snapshot.return_value = {'age': .3}
        with self.assertRaisesRegex(RuntimeError, 'Franka state is stale'):
            self.experiment.next_grasp_observation()

    def test_device_loss_and_user_exit_interrupt_retry_delay(self):
        self.record_failure()
        for error in (OSError(19, 'No such device'), KeyboardInterrupt()):
            self.experiment.pad.read.side_effect = error
            with self.assertRaises(type(error)):
                self.experiment.next_grasp_observation()
        self.experiment.robot.send_pose.assert_not_called()
        self.experiment.robot.gripper_start.assert_not_called()

    def test_initial_model_protocol_and_ik_configuration_errors_do_not_retry(self):
        for error in (WorkerError('CUDA inference failed'), ValueError('frame mismatch'),
                      RuntimeError('missing URDF'), TimeoutError('worker timed out')):
            with self.subTest(error=type(error).__name__), \
                    patch.object(self.experiment, 'begin_detection'), \
                    patch.object(self.experiment.grasp, 'poll', return_value={'result': 'placeholder'}), \
                    patch.object(self.experiment, 'prepare_detected', side_effect=error):
                with self.assertRaises(type(error)):
                    self.experiment.plan_initial_grasps()
            self.assertEqual(self.experiment.grasp_retry_count, 0)
            self.assertEqual(self.experiment.attempt, 0)
        self.experiment.robot.send_pose.assert_not_called()
        self.experiment.robot.gripper_start.assert_not_called()

    def test_successful_retry_announces_actual_ready_attempt_and_source_frame(self):
        sample = self.experiment.sample
        sample['frame']['arrays']['T_base_camera'] = np.eye(4)
        output = io.StringIO()
        with patch('cups.control.Controller'), redirect_stdout(output):
            self.experiment.install_grasps(sample, [{'selected_index': 5}])
        event = json.loads((Path(self.directory.name)/'events.jsonl').read_text().splitlines()[-1])
        self.assertEqual(event['event'], 'candidates_ready')
        self.assertEqual(event['attempt'], 1)
        self.assertEqual(event['frame_id'], sample['frame']['frame_id'])
        self.assertGreaterEqual(event['elapsed_s'], 0.)
        self.assertIn('READY: feasible grasp set installed; attempt=1;', output.getvalue())
        self.assertIn(f'frame={sample["frame"]["frame_id"]}; objects=1', output.getvalue())
        self.experiment.robot.send_pose.assert_not_called()

    def test_cloud_infeasibility_waits_for_fresh_frame_and_can_be_cancelled(self):
        self.experiment.pad.read.side_effect = KeyboardInterrupt()
        with patch.object(self.experiment, 'begin_detection',
                          side_effect=NoFeasibleGraspError('no depth in workspace')) as begin:
            with self.assertRaises(KeyboardInterrupt):
                self.experiment.plan_initial_grasps()
        self.assertEqual(begin.call_count, 1)
        self.assertEqual(self.experiment.grasp_retry_count, 1)
        self.assertEqual(self.experiment.attempt, 0)
        event = json.loads((Path(self.directory.name)/'events.jsonl').read_text().splitlines()[-1])
        self.assertEqual(event['stage'], 'cloud')
        self.assertIsNone(event['diagnostic_directory'])
        self.experiment.robot.send_pose.assert_not_called()
        self.experiment.robot.gripper_start.assert_not_called()


if __name__ == '__main__':
    unittest.main()
