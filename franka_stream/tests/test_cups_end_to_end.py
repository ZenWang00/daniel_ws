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

from cups.ipc import serve, atomic_json, _save_arrays
from cups.run import Experiment
from cups.vision_worker import frame_digest, frame_from_request


class EndToEndTests(unittest.TestCase):
    def exercise(self, live, *, check=False, mask_error=False, semantic_error=False, no_points=False):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(session=directory, calibration='unused', device='unused',
                api_config=None, live=live, check=check, headless=True,
                bounds_min=[0., -.7, .02], bounds_max=[.85, .7, .9])
            experiment = Experiment(args)
            pose = np.array([.5, 0, .3, 0, 0, 0, 1.])
            goal = pose.copy(); goal[0] += .01
            pre = goal.copy(); pre[0] -= .07
            grasp = dict(pregrasp_pose_world=pre.tolist(), close_pose_world=goal.tolist(),
                keypoint_index=7, width_m=.03, center_world=goal[:3].tolist(), depth_m=.02,
                rotation_world=np.eye(3).tolist(), object_name='cup_01', score=.8)
            semantic_calls = []
            mask_calls = []
            stages = []
            segmented = []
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
                def interfaces(self): return dict(ready=True)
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
                if op == 'check':
                    return dict(ready=True), {}
                if op == 'segment':
                    stages.append(op)
                    self.assertEqual(payload['config']['bounds_min'], args.bounds_min)
                    self.assertEqual(payload['frame_id'], selected_frame[0]['frame_id'])
                    self.assertEqual(payload['captured_at'], selected_frame[0]['captured_at'])
                    for key, value in selected_frame[0]['arrays'].items():
                        np.testing.assert_array_equal(arrays[key], value)
                    info = dict(frame_id=payload['frame_id'], captured_at=payload['captured_at'],
                        frame_sha256=frame_digest(frame_from_request(payload, arrays)),
                        masks=[dict(mask_id=1, area_px=100, bbox_xywh=[10, 10, 10, 10]),
                               dict(mask_id=2, area_px=1024, bbox_xywh=[0, 0, 32, 32])])
                    segmented.append(info)
                    return info, dict(numbered_masks_rgb=arrays['rgb'], rgb=arrays['rgb'])
                if op == 'propose':
                    stages.append(op)
                    self.assertEqual(arrays, {})
                    self.assertEqual(payload['selected_mask_ids'], [1, 2] if check else [1])
                    for key in ('frame_id', 'captured_at', 'frame_sha256'):
                        self.assertEqual(payload[key], segmented[0][key])
                    source = {k: payload[k] for k in ('frame_id', 'captured_at', 'frame_sha256')}
                    diagnostics = dict(source, schema_version=1,
                        selected_mask_ids=payload['selected_mask_ids'],
                        effective_config=dict(num_candidates_per_mask=8, min_dist_bt_keypoints=.025),
                        counts=dict(raw_candidates=0 if no_points else 2, merged_candidates=0 if no_points else 1),
                        per_mask=[], raw_candidates=[], final_candidates=[])
                    return dict(source, keypoint_diagnostics=diagnostics,
                        mask_members={} if no_points else {'1': [7]},
                        candidates=[] if no_points else [dict(id=7, world=goal[:3].tolist(), pixel_rc=[16, 16])]), dict(
                            raw_numbered_rgb=selected_frame[0]['arrays']['rgb'],
                            numbered_rgb=selected_frame[0]['arrays']['rgb'], rgb=selected_frame[0]['arrays']['rgb'])
                if op == 'initialize':
                    stages.append(op)
                return dict(frame_id=payload['frame_id'], captured_at=payload['captured_at'], ids=[7]), dict(
                    points=goal[None, :3], masks=np.ones((1, 32, 32), dtype=bool))

            def detector(op, payload, arrays):
                if op == 'check':
                    return dict(ready=True), {}
                detections.append(payload.copy())
                destination = Path(directory)/'grasp-diagnostics'/payload['diagnostic_id']
                destination.mkdir(parents=True, exist_ok=False)
                _save_arrays(destination/'input.npz', arrays)
                atomic_json(destination/'input.json', payload)
                rows = np.ones((1, 17))
                _save_arrays(destination/'inference.npz', dict(final_rows=rows, decoded_rows=rows,
                            post_collision_rows=rows, sampled_cloud=arrays['cloud'][:20]))
                atomic_json(destination/'inference.json', dict(payload, counts={'final_candidates': 1}))
                return dict(payload, diagnostics=dict(diagnostic_id=payload['diagnostic_id'])), dict(rows=rows)

            def mask_selection(task, payload, arrays, directory, config):
                stages.append('mask_selection')
                mask_calls.append(task)
                self.assertEqual(task, '抓取杯子')
                self.assertEqual(payload, segmented[0])
                np.testing.assert_array_equal(arrays['rgb'], selected_frame[0]['arrays']['rgb'])
                # The actual async wait must continue rendering while an API is pending.
                time.sleep(.06)
                if mask_error:
                    raise ValueError('No relevant masks')
                return [1]

            def semantics(*args):
                stages.append('semantic')
                semantic_calls.append(1)
                # Proposal evidence must already survive an API error or refusal.
                self.assertTrue((Path(directory)/'keypoint_diagnostics.json').is_file())
                self.assertTrue((Path(directory)/'raw_keypoints.png').is_file())
                self.assertTrue((Path(directory)/'numbered_keypoints.png').is_file())
                if semantic_error:
                    raise ValueError('Cup semantic evidence is insufficient')
                return [dict(keypoint_index=7, mask_id=1, weight=1., object_name='cup_01')]

            workers = [threading.Thread(target=serve, args=(directory, kind, handler), daemon=True)
                       for kind, handler in [('vision', vision), ('grasp', detector)]]
            for worker in workers: worker.start()
            try:
                with patch('cups.run.D405', Camera), patch('cups.run.CupPad', Pad), \
                     patch('cups.robot.Robot', Robot), patch('cups.kinematics.Validator', Validator), \
                     patch('cups.mask_selection.select_task_masks', side_effect=mask_selection), \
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
                    if no_points:
                        with self.assertRaisesRegex(ValueError, 'no valid workspace keypoints'):
                            experiment.check(frame) if check else experiment.initialize(frame)
                    elif check:
                        experiment.check(frame)
                        checks = json.loads((Path(directory)/'checks.json').read_text())
                        self.assertFalse(checks['task_mask_selection']['tested'])
                        self.assertFalse(checks['semantic_selection']['tested'])
                        self.assertFalse(checks['robot_commands_sent'])
                    elif mask_error:
                        with self.assertRaisesRegex(ValueError, 'No relevant masks'):
                            experiment.initialize(frame)
                    elif semantic_error:
                        with self.assertRaisesRegex(ValueError, 'semantic evidence is insufficient'):
                            experiment.initialize(frame)
                    else:
                        experiment.initialize(frame)
                        with self.assertRaises(KeyboardInterrupt):
                            experiment.loop()
                if not mask_error:
                    report = json.loads((Path(directory)/'keypoint_diagnostics.json').read_text())
                    self.assertEqual(report['counts'], dict(raw_candidates=0 if no_points else 2,
                                                           merged_candidates=0 if no_points else 1))
                    for key in ('frame_id', 'captured_at', 'frame_sha256'):
                        self.assertEqual(report[key], segmented[0][key])
                    self.assertEqual(report['task_mask_selection_tested'], not check)
                    for filename in report['files'].values():
                        np.testing.assert_array_equal(np.asarray(Image.open(Path(directory)/filename)),
                                                      frame['arrays']['rgb'])
                    events = [json.loads(line) for line in (Path(directory)/'events.jsonl').read_text().splitlines()]
                    diagnostic_events = [e for e in events if e['event'] == 'keypoint_proposal_diagnostics']
                    self.assertEqual(len(diagnostic_events), 1)  # No repeat on grasp-empty retry.
                    self.assertEqual(diagnostic_events[0]['counts'], report['counts'])
                for detection in detections:
                    destination = Path(directory)/'grasp-diagnostics'/detection['diagnostic_id']
                    record = json.loads((destination/'selection.json').read_text())
                    self.assertEqual(record['frame_id'], detection['frame_id'])
                    self.assertEqual(record['frame_sha256'], detection['frame_sha256'])
                    self.assertEqual(record['status'], 'check_only' if check else 'selected')
                    self.assertTrue((destination/'grasp_candidates.png').is_file())
                    self.assertEqual(record['stage_surface_matching']['final_rows']['row_count'], 1)
                if semantic_error or no_points:
                    self.assertEqual(stages, ['segment', 'propose'] if check else
                                     ['segment', 'mask_selection', 'propose'] + (['semantic'] if semantic_error else []))
                    self.assertEqual(semantic_calls, [1] if semantic_error else [])
                    self.assertEqual(detections, [])
                    self.assertEqual(experiment.robot.commands, [])
                    self.assertEqual(experiment.robot.actions, [])
                    return
                if check or mask_error:
                    self.assertEqual(semantic_calls, [])
                    self.assertEqual(mask_calls, ['抓取杯子'] if mask_error else [])
                    self.assertEqual(stages, ['segment', 'mask_selection'] if mask_error else
                                     ['segment', 'propose', 'initialize'])
                    self.assertEqual(experiment.robot.commands, [])
                    self.assertEqual(experiment.robot.actions, [])
                    if mask_error:
                        self.assertEqual(detections, [])
                        self.assertFalse((Path(directory)/'keypoint_diagnostics.json').exists())
                    return
                self.assertEqual(len(semantic_calls), 1)
                self.assertEqual(mask_calls, ['抓取杯子'])
                self.assertEqual(stages, ['segment', 'mask_selection', 'propose', 'semantic', 'initialize'])
                self.assertTrue(any(i > frame['frame_id'] for i in preview_frames))
                if live:
                    self.assertEqual(experiment.controller.phase, 'held_unverified')
                    self.assertEqual(experiment.robot.actions, ['grasp', 'open', 'grasp'])
                    self.assertEqual(len(detections), 2)
                    self.assertEqual([d['diagnostic_id'] for d in detections], ['attempt-0001', 'attempt-0002'])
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

    def test_check_exercises_all_masks_without_either_vlm_call(self):
        self.exercise(False, check=True)

    def test_mask_selection_failure_stops_before_points_semantics_or_commands(self):
        self.exercise(True, mask_error=True)

    def test_semantic_failure_retains_all_proposal_diagnostics_before_commands(self):
        self.exercise(True, semantic_error=True)

    def test_empty_proposal_is_logged_then_stops_before_semantics(self):
        self.exercise(True, no_points=True)

    def test_check_empty_proposal_is_logged_without_api_or_commands(self):
        self.exercise(False, check=True, no_points=True)


if __name__ == '__main__':
    unittest.main()
