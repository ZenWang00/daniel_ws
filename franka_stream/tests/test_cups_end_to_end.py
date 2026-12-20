"""Exercise the real runner/IPC/state machine with simulated hardware only."""
import argparse
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from cups.ipc import serve
from cups.run import Experiment


class EndToEndTests(unittest.TestCase):
    def exercise(self, live):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(session=directory, calibration='unused', device='unused',
                api_config=None, live=live, check=False, headless=True,
                bounds_min=[0., -.7, .02], bounds_max=[.85, .7, .9])
            experiment = Experiment(args)
            pose = np.array([.5, 0, .3, 0, 0, 0, 1.])
            goal = pose.copy(); goal[0] += .01
            pre = goal.copy(); pre[0] -= .07
            grasp = dict(pregrasp_pose_world=pre.tolist(), close_pose_world=goal.tolist(),
                keypoint_index=7, width_m=.03, center_world=goal[:3].tolist(), depth_m=.02,
                rotation_world=np.eye(3).tolist(), object_name='cup_01', score=.8)
            semantic_calls = []
            detections = []
            camera_counter = [0]
            selected_frame = []
            preview_frames = []

            class Camera:
                manifest = {'calibration_sha256': 'test', 'physical_accuracy_verified': False}
                def __init__(self, path): self.stable_polls = 0
                def start(self): return self
                def latest(self):
                    camera_counter[0] += 1
                    return dict(frame_id=camera_counter[0], captured_at=time.monotonic(), arrays=dict(
                        rgb=np.full((32, 32, 3), camera_counter[0] % 255, np.uint8),
                        depth=np.full((32, 32), .3+camera_counter[0]*.0001, np.float32),
                        intrinsic=np.array([[100., 0, 16], [0, 100, 16], [0, 0, 1.]]),
                        T_base_camera=np.eye(4)),
                        startup_stability=dict(ready=self.stable_polls >= 3, elapsed_seconds=2.1,
                            frames_observed=35, window_frames=15, basis='image_and_depth_only'),
                        sensor_metadata={'color': {'frame_number': camera_counter[0]},
                                         'depth': {'frame_number': camera_counter[0]}})
                def latest_stable(self):
                    self.stable_polls += 1
                    frame = self.latest()
                    if self.stable_polls >= 3:
                        selected_frame.append(frame)
                        return frame
                    return None
                def close(self): pass

            class Robot:
                def __init__(self, live=False):
                    self.live = live; self.pose = pose.copy(); self.commands = []; self.actions = []
                    self.grasp_count = 0; self.closed = False
                def snapshot(self):
                    return dict(pose=self.pose.copy(), q=np.zeros(7), F_T_EE=np.eye(4),
                                frame='fr3_link0', age=0., width=.08, width_age=0.)
                def send_pose(self, value):
                    assert self.live
                    self.commands.append(value.copy()); self.pose = value.copy()
                def gripper_start(self, kind, width, force=20.):
                    assert self.live
                    self.actions.append(kind)
                    if kind == 'grasp':
                        self.grasp_count += 1
                    return dict(kind=kind, attempt=self.grasp_count)
                def gripper_poll(self, handle):
                    failed = handle['kind'] == 'grasp' and handle['attempt'] == 1
                    return dict(status='failed' if failed else 'succeeded', error='', width=.03, width_age=0.)
                def gripper_cancel(self, handle):
                    self.actions.append('cancel')
                def close(self): self.closed = True

            class Validator:
                urdf_sha256 = 'test-model'
                fk_errors = dict(position_m=0., angle_rad=0.)
                def __init__(self, *args): pass

            class Pad:
                name = 'test-xbox'
                def __init__(self, device): self.counts = {}; self.total = 0
                def __enter__(self): return self
                def read(self):
                    self.total += 1
                    if experiment.controller is None:
                        return dict(stick=np.zeros(2), enabled=False, a_pressed=False)
                    if experiment.controller.phase == 'held_unverified':
                        raise KeyboardInterrupt
                    if not live and self.total > 50:
                        raise KeyboardInterrupt
                    if self.total > 5000:
                        raise RuntimeError('Simulated experiment did not finish')
                    attempt = experiment.attempt
                    self.counts[attempt] = self.counts.get(attempt, 0)+1
                    tick = self.counts[attempt]
                    return dict(stick=np.zeros(2), enabled=tick >= 2, a_pressed=tick == 3)
                def close(self): pass

            def vision(op, payload, arrays):
                if op == 'propose':
                    self.assertEqual(payload['config']['bounds_min'], args.bounds_min)
                    self.assertEqual(payload['frame_id'], selected_frame[0]['frame_id'])
                    self.assertEqual(payload['captured_at'], selected_frame[0]['captured_at'])
                    for key, value in selected_frame[0]['arrays'].items():
                        np.testing.assert_array_equal(arrays[key], value)
                    return dict(frame_id=payload['frame_id'], mask_members={'1': [7]},
                        candidates=[dict(id=7, world=goal[:3].tolist(), pixel_rc=[16, 16])]), dict(
                            numbered_rgb=arrays['rgb'], rgb=arrays['rgb'])
                return dict(frame_id=payload['frame_id'], captured_at=payload['captured_at'], ids=[7]), dict(
                    points=goal[None, :3], masks=np.ones((1, 32, 32), dtype=bool))

            def detector(op, payload, arrays):
                detections.append(payload.copy())
                return payload, dict(rows=np.ones((1, 17)))

            def semantics(*args):
                semantic_calls.append(1)
                return [dict(keypoint_index=7, mask_id=1, weight=1., object_name='cup_01')]

            workers = [threading.Thread(target=serve, args=(directory, kind, handler), daemon=True)
                       for kind, handler in [('vision', vision), ('grasp', detector)]]
            for worker in workers: worker.start()
            try:
                with patch('cups.run.D405', Camera), patch('cups.run.CupPad', Pad), \
                     patch('cups.robot.Robot', Robot), patch('cups.kinematics.Validator', Validator), \
                     patch('cups.semantic.select_cups', side_effect=semantics), \
                     patch.object(experiment, 'show', side_effect=lambda f, state=None: preview_frames.append(f['frame_id'])), \
                     patch.object(experiment, 'prepare', return_value=[grasp]):
                    frame = experiment.startup()
                    self.assertIs(frame, selected_frame[0])
                    self.assertGreater(frame['frame_id'], 1)
                    self.assertTrue(any(i < frame['frame_id'] for i in preview_frames))
                    recorded = json.loads((Path(directory)/'initial_frame.json').read_text())
                    self.assertEqual(recorded['frame_id'], frame['frame_id'])
                    self.assertEqual(recorded['captured_at'], frame['captured_at'])
                    self.assertEqual(recorded['sensor_metadata'], frame['sensor_metadata'])
                    with np.load(Path(directory)/'initial_rgbd.npz', allow_pickle=False) as saved:
                        for key, value in frame['arrays'].items():
                            np.testing.assert_array_equal(saved[key], value)
                    from PIL import Image
                    np.testing.assert_array_equal(np.asarray(Image.open(Path(directory)/'initial_rgb.png')),
                                                  frame['arrays']['rgb'])
                    experiment.initialize(frame)
                    with self.assertRaises(KeyboardInterrupt):
                        experiment.loop()
                self.assertEqual(len(semantic_calls), 1)
                if live:
                    self.assertEqual(experiment.controller.phase, 'held_unverified')
                    self.assertEqual(experiment.robot.actions, ['grasp', 'open', 'grasp'])
                    self.assertEqual(len(detections), 2)
                    self.assertGreater(detections[1]['captured_at'], detections[0]['captured_at'])
                    self.assertEqual(experiment.attempt, 2)
                else:
                    self.assertEqual(experiment.robot.commands, [])
                    self.assertEqual(experiment.robot.actions, [])
                    self.assertEqual(experiment.controller.phase, 'approach')
            finally:
                experiment.close()
                for worker in workers: worker.join(timeout=2)

    def test_preview_never_executes_pose_or_gripper_even_when_a_pressed(self):
        self.exercise(False)

    def test_live_adapter_empty_retry_retains_semantics_then_holds_unverified(self):
        self.exercise(True)


if __name__ == '__main__':
    unittest.main()
