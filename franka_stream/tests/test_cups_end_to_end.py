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
from cups.grasp_selection import NoFeasibleGraspError, build_cloud
from cups.run import Experiment
from cups.input import InputGate
from cups.vision_worker import frame_digest, frame_from_request


class EndToEndTests(unittest.TestCase):
    def exercise(self, live, *, check=False, mask_error=False, semantic_error=False, no_points=False,
                 initial_failures=0, replan_failures=0, cloud_failures=0, invalid_tracks=0,
                 empty_detection=False, toggle_lb=False, stick_speed=.03,
                 manual_replan=False, grasp_feedback_status="succeeded"):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(session=directory, calibration='unused', device='unused',
                api_config=None, live=live, check=check, headless=True,
                stick_speed=stick_speed,
                bounds_min=[0., -.7, .02], bounds_max=[.85, .7, .9])
            experiment = Experiment(args)
            pose = np.array([.5, 0, .3, 0, 0, 0, 1.])
            goal = pose.copy(); goal[0] += .01
            pre = goal.copy(); pre[0] -= .07
            grasp = dict(pregrasp_pose_world=pre.tolist(), close_pose_world=goal.tolist(),
                keypoint_index=7, width_m=.03, center_world=goal[:3].tolist(), depth_m=.02,
                rotation_world=np.eye(3).tolist(), object_name='cylinder_01', score=.8)
            semantic_calls = []
            mask_calls = []
            stages = []
            segmented = []
            detections = []
            failed_detections = []
            tracked_frames = []
            cloud_rejections = []
            remaining_failures = [initial_failures, replan_failures]
            replan_heartbeats = []
            cloud_heartbeats = []
            terminal_ticks = []
            complete_poses = {}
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
                def check_controller(self, state=None):
                    assert self.live
                    return dict(state='active', age_s=.01)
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
                    status = grasp_feedback_status if handle["kind"] == "grasp" else "succeeded"
                    return dict(status=status, error="", width=.03, width_age=0.,
                                ros_status=4 if status == "succeeded" else 6,
                                action_success=status == "succeeded")
                def gripper_cancel(self, handle):
                    self.actions.append('cancel')
                def close(self): self.closed = True

            class Validator:
                urdf_sha256 = 'test-model'
                fk_errors = dict(position_m=0., angle_rad=0.)
                def __init__(self, *args): pass

            class Pad:
                name = 'test-xbox'
                def __init__(self, device):
                    self.counts = {}; self.total = 0; self.gate = InputGate()
                def __enter__(self): return self
                def read(self):
                    self.total += 1
                    if experiment.controller is None:
                        return self.gate.update([0., 0.], False, False)
                    if not live and not manual_replan and self.total > 50:
                        raise KeyboardInterrupt
                    if self.total > 5000:
                        raise RuntimeError('Simulated experiment did not finish')
                    attempt, phase = experiment.attempt, experiment.controller.phase
                    key = (attempt, phase)
                    self.counts[key] = self.counts.get(key, 0)+1
                    tick = self.counts[key]
                    lb = bool(toggle_lb and tick % 2)
                    if not live and manual_replan and phase == 'approach':
                        if attempt == 2 and tick >= 8:
                            raise KeyboardInterrupt
                        return self.gate.update([0., 0.], lb, False,
                                                b=attempt == 1 and tick == 6)
                    if phase == 'grasp_complete':
                        complete_poses.setdefault(attempt, experiment.robot.pose.copy())
                        np.testing.assert_allclose(experiment.robot.pose, complete_poses[attempt])
                        terminal_ticks.append((attempt, tick))
                        # Stick and new A presses after closure cannot start a
                        # second grasp, open the hand, or leave the held pose.
                        if tick >= 8 and (not manual_replan or attempt == 2):
                            raise KeyboardInterrupt
                        b = bool(manual_replan and attempt == 1 and tick == 6)
                        return self.gate.update([.4, -.6], lb, tick % 2 == 0, b=b)
                    if phase == 'replanning':
                        # Keep A held and pulse B while async inference is busy.
                        return self.gate.update([.4, -.6], lb, True, b=tick in (3, 5))
                    if phase == 'approach' and attempt > 1:
                        # Installing new poses resets the gate: held A/deflected
                        # stick cannot execute until neutral and a new A edge.
                        if tick <= 5:
                            self.assert_no_second_grasp()
                        return self.gate.update([.4, -.6] if tick <= 3 else [0., 0.],
                                                lb, tick != 5)
                    return self.gate.update([0., 0.], lb, phase == 'approach' and tick == 3)
                def assert_no_second_grasp(self):
                    if experiment.robot.actions != ['grasp']:
                        raise AssertionError('Replanning executed an automatic gripper command')
                def close(self): pass

            def vision(op, payload, arrays):
                if op == 'check':
                    return dict(ready=True), {}
                if op == 'segment':
                    stages.append(op)
                    # Keypoints may lie lower than any commanded EE pose.
                    self.assertEqual(payload['config']['bounds_min'], [*args.bounds_min[:2], -.03])
                    self.assertEqual(experiment.bounds_min.tolist(), args.bounds_min)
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
                        selected_mask_ids=payload['selected_mask_ids'], sampled_mask_ids=[1],
                        clustering=dict(position_components=3),
                        dropped_part_masks=[dict(mask_id=2, inside_mask_id=1, containment=1., mask_pixels=9)]
                                           if check else [],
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
                if op == 'track':
                    tracked_frames.append(payload['frame_id'])
                    if len(tracked_frames) <= invalid_tracks:
                        return dict(frame_id=payload['frame_id'], captured_at=payload['captured_at'], ids=[7]), dict(
                            points=np.full((1, 3), np.nan), masks=np.zeros((1, 32, 32), dtype=bool))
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
                self.assertTrue(np.isfinite(arrays['points']).all())
                self.assertTrue(arrays['masks'].any())
                self.assertEqual(arrays['generation_masks'].shape, (4, len(arrays['cloud'])))
                self.assertEqual(payload['context']['generation_ranges_m'], [.03, .12, .15, None])
                self.assertEqual(payload['context']['generation_point_counts'],
                                 arrays['generation_masks'].sum(axis=1).tolist())
                rows = np.ones((0 if empty_detection else 1, 17))
                _save_arrays(destination/'inference.npz', dict(final_rows=rows, decoded_rows=rows,
                            post_collision_rows=rows, sampled_cloud=arrays['cloud'][:20]))
                atomic_json(destination/'inference.json', dict(payload, counts={'final_candidates': len(rows)}))
                return dict(payload, diagnostics=dict(diagnostic_id=payload['diagnostic_id'])), dict(rows=rows)

            def cloud(*args):
                if experiment.replan_requested_at is not None:
                    before = len(experiment.robot.commands)
                    hold = experiment.replan_hold_pose.copy()
                    drawn = len(preview_frames)
                    time.sleep(.25)  # Longer than the live control watchdog.
                    self.assertEqual(len(preview_frames), drawn)  # Drawing would wait for this thread.
                    cloud_heartbeats.append(len(experiment.robot.commands)-before)
                    for command in experiment.robot.commands[before:]:
                        np.testing.assert_allclose(command, hold)
                    self.assertEqual(experiment.robot.actions, ['grasp'] if live else [])
                if len(cloud_rejections) < cloud_failures:
                    cloud_rejections.append(experiment.sample['frame']['frame_id'])
                    raise NoFeasibleGraspError('Cup has no unambiguous measured depth in workspace')
                return build_cloud(*args)

            def prepare(sample, rows, diagnostics=None):
                self.assertEqual(experiment.ids, [7])
                self.assertEqual(experiment.names, ['cylinder_01'])
                self.assertEqual(experiment.weights, [1.])
                slot = 0 if experiment.controller is None else 1
                if slot == 0:
                    self.assertEqual(experiment.robot.commands, [])
                    self.assertEqual(experiment.robot.actions, [])
                else:
                    self.assertEqual(experiment.controller.phase, 'replanning')
                    self.assertEqual(experiment.robot.actions, ['grasp'] if live else [])
                    self.assertGreater(sample['frame']['captured_at'], experiment.replan_requested_at)
                    self.assertGreater(sample['frame']['frame_id'], experiment.replan_frame_id)
                    # Async B replanning keeps publishing the measured hold pose,
                    # including when candidate validation fails and retries.
                    before = len(experiment.robot.commands)
                    drawn = len(preview_frames)
                    time.sleep(.08)
                    self.assertEqual(len(preview_frames), drawn)
                    replan_heartbeats.append(len(experiment.robot.commands)-before)
                    for command in experiment.robot.commands[before:]:
                        np.testing.assert_allclose(command, experiment.replan_hold_pose)
                if remaining_failures[slot]:
                    remaining_failures[slot] -= 1
                    failed_detections.append(sample['frame']['frame_id'])
                    raise NoFeasibleGraspError('No feasible grasp after width/IK checks')
                return [grasp]

            def mask_selection(task, payload, arrays, directory, config):
                stages.append('mask_selection')
                mask_calls.append(task)
                self.assertEqual(task, '抓取一个黑色圆柱体')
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
                    raise ValueError('Object semantic evidence is insufficient')
                return [dict(keypoint_index=7, mask_id=1, weight=1., object_name='cylinder_01')]

            workers = [threading.Thread(target=serve, args=(directory, kind, handler), daemon=True)
                       for kind, handler in [('vision', vision), ('grasp', detector)]]
            for worker in workers: worker.start()
            try:
                with patch('cups.run.D405', Camera), patch('cups.run.CupPad', Pad), \
                     patch('cups.robot.Robot', Robot), patch('cups.kinematics.Validator', Validator), \
                     patch('cups.mask_selection.select_task_masks', side_effect=mask_selection), \
                     patch('cups.semantic.select_cups', side_effect=semantics), \
                     patch('cups.run.GRASP_RETRY_DELAY_SECONDS', 0.), \
                     patch('cups.grasp_selection.build_cloud', side_effect=cloud), \
                     patch.object(experiment, 'show', side_effect=lambda f, state=None: preview_frames.append(f['frame_id'])), \
                     patch.object(experiment, 'prepare', side_effect=prepare):
                    frame = experiment.startup()
                    self.assertIs(frame, selected_frame[0])
                    self.assertGreater(frame['frame_id'], 1)
                    self.assertTrue(any(i < frame['frame_id'] for i in preview_frames))
                    session = json.loads((Path(directory)/'session.json').read_text())
                    self.assertEqual(session['task'], '抓取一个黑色圆柱体')
                    self.assertFalse(session['requires_lb'])
                    self.assertEqual(session['input_policy'], 'neutral_stick_then_direct_a_confirm_v1')
                    self.assertEqual(session['stick_speed_m_s'], stick_speed)
                    self.assertEqual(session['capture_speed_m_s'], .01)
                    self.assertEqual(session['capture_turn_speed_rad_s'], .3)
                    self.assertEqual(session['controller_health'], dict(state='active', age_s=.01) if live else None)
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
                        self.assertEqual(checks['grasp_rows'], 0 if empty_detection else 1)
                    elif mask_error:
                        with self.assertRaisesRegex(ValueError, 'No relevant masks'):
                            experiment.initialize(frame)
                    elif semantic_error:
                        with self.assertRaisesRegex(ValueError, 'semantic evidence is insufficient'):
                            experiment.initialize(frame)
                    else:
                        experiment.initialize(frame)
                        self.assertEqual(experiment.controller.core.approach_speed, stick_speed)
                        np.testing.assert_allclose(experiment.controller.core.confidence, [1.])
                        with self.assertRaises(KeyboardInterrupt):
                            experiment.loop()
                        self.assertEqual(experiment.controller.core.approach_speed, stick_speed)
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
                    self.assertEqual(len(diagnostic_events), 1)  # B does not repeat segmentation/keypoint selection.
                    self.assertEqual(diagnostic_events[0]['counts'], report['counts'])
                    for key in ('clustering', 'selected_mask_ids', 'sampled_mask_ids', 'dropped_part_masks'):
                        self.assertEqual(diagnostic_events[0][key], report[key])
                for detection in detections:
                    destination = Path(directory)/'grasp-diagnostics'/detection['diagnostic_id']
                    record = json.loads((destination/'selection.json').read_text())
                    self.assertEqual(record['frame_id'], detection['frame_id'])
                    self.assertEqual(record['frame_sha256'], detection['frame_sha256'])
                    failed = detection['frame_id'] in failed_detections
                    self.assertEqual(record['status'], 'check_only' if check else 'error' if failed else 'selected')
                    if failed:
                        self.assertIn('NoFeasibleGraspError', record['error'])
                    self.assertTrue((destination/'grasp_candidates.png').is_file())
                    self.assertEqual(record['stage_surface_matching']['final_rows']['row_count'],
                                     0 if empty_detection else 1)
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
                    self.assertEqual(mask_calls, ['抓取一个黑色圆柱体'] if mask_error else [])
                    self.assertEqual(stages, ['segment', 'mask_selection'] if mask_error else
                                     ['segment', 'propose', 'initialize'])
                    self.assertEqual(experiment.robot.commands, [])
                    self.assertEqual(experiment.robot.actions, [])
                    if mask_error:
                        self.assertEqual(detections, [])
                        self.assertFalse((Path(directory)/'keypoint_diagnostics.json').exists())
                    else:
                        self.assertEqual(len(detections), 1)
                        self.assertEqual(experiment.grasp_retry_count, 0)
                    return
                self.assertEqual(len(semantic_calls), 1)
                self.assertEqual(mask_calls, ['抓取一个黑色圆柱体'])
                self.assertEqual(stages, ['segment', 'mask_selection', 'propose', 'semantic', 'initialize'])
                self.assertTrue(any(i > frame['frame_id'] for i in preview_frames))
                retries = [e for e in events if e['event'] == 'grasp_retry_scheduled']
                self.assertEqual(len(retries), initial_failures+replan_failures+cloud_failures)
                self.assertEqual(experiment.grasp_retry_count, len(retries))
                self.assertEqual(remaining_failures, [0, 0])
                self.assertEqual(len(cloud_rejections), cloud_failures)
                for previous, current in zip(detections, detections[1:]):
                    self.assertGreater(current['frame_id'], previous['frame_id'])
                    self.assertGreater(current['captured_at'], previous['captured_at'])
                for retry in retries:
                    later = next(d for d in detections if d['frame_id'] > retry['frame_id'])
                    self.assertGreater(later['captured_at'], retry['retry_after'])
                    self.assertIn(later['frame_id'], tracked_frames)
                    if retry['stage'] == 'cloud':
                        self.assertIsNone(retry['diagnostic_directory'])
                    else:
                        self.assertTrue((Path(directory)/retry['diagnostic_directory']/'selection.json').is_file())
                self.assertTrue(all(d['frame_id'] not in tracked_frames[:invalid_tracks] for d in detections))
                for attempt in range(1, experiment.attempt+1):
                    saved = json.loads((Path(directory)/f'attempt-{attempt}.json').read_text())
                    self.assertEqual(saved['ids'], [7])
                    self.assertEqual(saved['weights'], [1.])
                    self.assertNotIn(saved['frame_id'], failed_detections+cloud_rejections)
                self.assertEqual([d['diagnostic_id'] for d in detections],
                                 [f'attempt-{i+1:04d}' for i in range(len(detections))])
                if live:
                    expected_attempts = 2 if manual_replan else 1
                    self.assertEqual(experiment.controller.phase, 'grasp_complete')
                    self.assertEqual(experiment.robot.actions, ['grasp'] * expected_attempts)
                    self.assertEqual(len(detections), expected_attempts+initial_failures+replan_failures)
                    self.assertEqual(experiment.attempt, expected_attempts)
                    self.assertTrue(terminal_ticks)
                    complete_events = [e for e in events if e['event'] == 'state'
                        and e.get('transition') == 'gripper_action_finished_manual_verification']
                    self.assertEqual(len(complete_events), expected_attempts)
                    for event in complete_events:
                        self.assertEqual(event['gripper_feedback']['status'], grasp_feedback_status)
                        self.assertIsNone(event['gripper_command'])
                        self.assertEqual(event['grasp_verification'], 'manual')
                    requests = [e for e in events if e['event'] == 'replan_requested']
                    self.assertEqual(len(requests), int(manual_replan))
                    self.assertNotIn('empty_grasp', [e.get('transition') for e in events])
                    self.assertNotIn('opening', [e.get('phase') for e in events])
                    if manual_replan:
                        saved = json.loads((Path(directory)/'attempt-2.json').read_text())
                        self.assertEqual(saved['trigger'], 'B')
                        self.assertEqual(saved['replan_requested_at'], requests[0]['requested_at'])
                        self.assertGreater(saved['captured_at'], requests[0]['requested_at'])
                        self.assertGreater(saved['frame_id'], requests[0]['previous_frame_id'])
                        self.assertEqual(len(replan_heartbeats), 1+replan_failures)
                        self.assertTrue(all(count >= 2 for count in replan_heartbeats))
                        self.assertEqual(len(cloud_heartbeats), 1+replan_failures)
                        self.assertTrue(all(count >= 5 for count in cloud_heartbeats))
                        self.assertTrue(any(e['event'] == 'replan_ignored' for e in events))
                else:
                    self.assertEqual(experiment.robot.commands, [])
                    self.assertEqual(experiment.robot.actions, [])
                    self.assertEqual(experiment.controller.phase, 'approach')
                    expected_attempts = 2 if manual_replan else 1
                    self.assertEqual(experiment.attempt, expected_attempts)
                    self.assertEqual(len(detections), expected_attempts+initial_failures+replan_failures)
                    requests = [e for e in events if e['event'] == 'replan_requested']
                    self.assertEqual(len(requests), int(manual_replan))
                    if manual_replan:
                        saved = json.loads((Path(directory)/'attempt-2.json').read_text())
                        self.assertEqual(saved['trigger'], 'B')
                        self.assertEqual(saved['replan_requested_at'], requests[0]['requested_at'])
                        self.assertGreater(saved['captured_at'], requests[0]['requested_at'])
                        self.assertGreater(saved['frame_id'], requests[0]['previous_frame_id'])
                        self.assertEqual(saved['ids'], [7])
                        self.assertEqual(saved['weights'], [1.])
            finally:
                experiment.close()
                for worker in workers: worker.join(timeout=2)

    def test_preview_never_executes_pose_or_gripper_even_when_a_pressed(self):
        self.exercise(False)

    def test_preview_b_refreshes_before_first_capture_without_robot_commands(self):
        self.exercise(False, manual_replan=True)

    def test_live_success_waits_for_human_without_releasing_or_regrasping(self):
        self.exercise(True)

    def test_live_failed_result_waits_for_human_without_releasing_or_regrasping(self):
        self.exercise(True, grasp_feedback_status="failed")

    def test_custom_stick_speed_survives_manual_b_replan(self):
        self.exercise(True, stick_speed=.01, manual_replan=True)

    def test_lb_toggling_does_not_abort_capture_or_trigger_release(self):
        self.exercise(True, toggle_lb=True, grasp_feedback_status="failed")

    def test_check_exercises_all_masks_without_either_vlm_call(self):
        self.exercise(False, check=True)

    def test_initial_grasp_retries_past_three_failures_without_repeating_semantics(self):
        self.exercise(False, initial_failures=4)

    def test_b_replanning_uses_fresh_frame_keeps_hold_and_retries_without_vlm(self):
        self.exercise(True, initial_failures=2, replan_failures=2, manual_replan=True,
                      grasp_feedback_status="failed")

    def test_cloud_rejection_waits_for_new_valid_tracking_before_inference(self):
        self.exercise(False, cloud_failures=2, invalid_tracks=2)

    def test_check_with_no_grasp_rows_is_bounded_without_retry_or_commands(self):
        self.exercise(False, check=True, empty_detection=True)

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
