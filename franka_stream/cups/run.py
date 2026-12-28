"""D405 grasp experiment. Preview is default; --live enables direct stick/A execution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

from . import BASELINE_COMMIT
from .camera import D405
from .control_diagnostics import ControlTrace
from .control import CAPTURE_RADIUS_M, CAPTURE_SPEED, CAPTURE_TURN_SPEED, DEFAULT_STICK_SPEED, validate_stick_speed
from .display import render, input_mapping
from .input import CupPad, InputGate
from .ipc import WorkerClient, atomic_json
from .grasp_selection import NoFeasibleGraspError
from .screen_recording import FPS, ScreenRecording
from .semantic import TASK


GRASP_RETRY_DELAY_SECONDS = 1.
# Lowest base Z at which an object pixel may become a keypoint. It only decides
# what the camera may describe; commanded EE poses keep using --bounds-min.
# The table lies near -0.037 m with the mount04 calibration, so -0.03 reaches the
# low end of a lying tube and the lower cup wall. Re-check it after recalibration.
DEFAULT_KEYPOINT_MIN_Z = -.03


def load_api_config(path=None):
    keys = ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'CUPS_MODEL', 'MASK_SELECTION_MODEL')
    values = {}
    if path:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            key, sep, value = line.partition('=')
            if not sep or key.strip() not in keys:
                raise ValueError('Cup API config accepts only ' + ', '.join(keys))
            values[key.strip()] = value.strip().strip('\"\'')
    values.update({key: os.environ[key] for key in keys if os.environ.get(key)})
    return values


def frame_payload(frame, **extra):
    return dict(frame_id=frame['frame_id'], captured_at=frame['captured_at'], **extra)


def observation(frame, response, ids):
    """Bind masks/points to their exact source snapshot, never the newest RGB-D."""
    p, a = response['payload'], response['arrays']
    if (p['frame_id'] != frame['frame_id'] or p['captured_at'] != frame['captured_at']
            or p['ids'] != list(ids)):
        raise ValueError('Vision returned a different frame, capture time or keypoint identity')
    if (a['points'].shape != (len(ids), 3) or a['masks'].dtype != bool
            or a['masks'].shape != (len(ids), *frame['arrays']['depth'].shape)):
        raise ValueError('Tracking result dimensions do not match its RGB-D frame')
    return dict(frame=frame, points=a['points'], masks=a['masks'])


def usable_observation(sample):
    valid_depth = np.isfinite(sample['frame']['arrays']['depth']) & (sample['frame']['arrays']['depth'] > 0)
    return (np.isfinite(sample['points']).all()
            and all(np.any(mask & valid_depth) for mask in sample['masks']))


class Experiment:
    cups_fixed_per_attempt = True

    def __init__(self, args):
        self.task = TASK
        self.started_at = time.monotonic()
        self.loop_started_at = None
        self.first_target_published_at = None
        self.runtime_location = 'startup'
        self.last_announced_phase = None
        self.args = args
        self.stick_speed = validate_stick_speed(getattr(args, 'stick_speed', DEFAULT_STICK_SPEED))
        self.directory = Path(args.session)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.camera = self.robot = self.pad = None
        self.vision = WorkerClient(self.directory, 'vision', timeout=240)
        self.grasp = WorkerClient(self.directory, 'grasp', timeout=120)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cup-preparation')
        self.last_render = 0.
        self.recording = ScreenRecording(self.directory/'monitor.avi')
        self.ids, self.names, self.weights, self.grasps = [], [], [], []
        self.sample = self.controller = self.handle = None
        self.status = 'Starting'
        self.result = {}
        self.closed = False
        self.events = (self.directory/'events.jsonl').open('a', buffering=1)
        self.attempt = 0
        self.detection_count = 0
        self.grasp_retry_count = 0
        self.grasp_retry_frame = None
        self.grasp_retry_after = self.grasp_retry_due = 0.
        self.grasp_retry_message = None
        self.replan_requested_at = None
        self.replan_hold_pose = None
        self.replan_frame_id = None
        self.mapping = None
        self.last_logged = None
        self.control_trace = ControlTrace()
        self.failure = None
        self.bounds_min = np.asarray(args.bounds_min, dtype=float)
        self.bounds_max = np.asarray(args.bounds_max, dtype=float)
        if np.any(self.bounds_min >= self.bounds_max):
            raise ValueError('Invalid workspace bounds')
        self.keypoint_min_z = float(getattr(args, 'keypoint_min_z', DEFAULT_KEYPOINT_MIN_Z))
        if not np.isfinite(self.keypoint_min_z) or self.keypoint_min_z >= self.bounds_max[2]:
            raise ValueError('Keypoint minimum Z must be finite and below the workspace top')

    def log(self, event, **fields):
        def numeric(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(type(value).__name__)
        self.events.write(json.dumps(dict(time=time.monotonic(), event=event, **fields),
                                     default=numeric, allow_nan=False)+'\n')

    def announce(self, message, *, event=None, **fields):
        """Print bounded milestones, never individual input or target samples."""
        elapsed = max(0., time.monotonic() - self.started_at)
        print(f'[daniel-cups +{elapsed:.2f}s] {message}', flush=True)
        if event is not None:
            self.log(event, elapsed_s=elapsed, **fields)

    def show(self, frame, state=None):
        import cv2
        if self.args.headless or time.monotonic()-self.last_render < 1/15:
            return
        self.last_render = time.monotonic()
        image = render(frame, **self.display_state(state))
        if self.recording.add(image):
            self.log('screen_recording_started', file=self.recording.path.name, fps=FPS,
                     started_at=self.recording.started_at)
        cv2.imshow('Daniel | Franka | D405', image)
        if cv2.waitKey(1) & 0xff in (ord('q'), 27):
            raise KeyboardInterrupt

    def display_state(self, state=None):
        result = self.result
        return dict(ids=self.ids, points=None if self.sample is None else self.sample['points'],
                       grasps=self.grasps, confidence=result.get('confidence'), selected=result.get('selected'),
                       locked=result.get('locked'), phase=result.get('phase', 'preparing'),
                       live=self.args.live, enabled=bool(state and state['enabled']), status=self.status,
                       tracking_age=None if self.sample is None else time.monotonic()-self.sample['frame']['captured_at'],
                       mapping=self.mapping)

    def wait(self, poll, status, timeout=240):
        self.status = status
        self.runtime_location = 'wait'
        self.announce(status)
        deadline = time.monotonic()+timeout
        while True:
            if self.args.live and self.robot is not None:
                self.runtime_location = 'wait/check_controller'
                self.robot.check_controller()
            self.runtime_location = 'wait/poll_worker'
            result = poll()
            if result is not None:
                self.runtime_location = 'after_wait'
                return result
            if time.monotonic() > deadline:
                raise TimeoutError(status)
            self.runtime_location = 'wait/read_devices'
            state = self.pad.read() if self.pad is not None else None
            frame = self.camera.latest() if self.camera is not None else None
            if frame is not None:
                self.show(frame, state)
            time.sleep(.015)

    def exchange(self, client, op, payload=None, arrays=None, status=None):
        client.submit(op, payload, arrays)
        return self.wait(client.poll, status or op)

    def future(self, function, *args, status):
        pending = self.pool.submit(function, *args)
        return self.wait(lambda: pending.result() if pending.done() else None, status)

    def save_camera_frame(self, frame, prefix):
        """Keep the exact rectified RGB-D used for initialization/rejection."""
        from PIL import Image
        image_path = self.directory / f'{prefix}_rgb.png'
        Image.fromarray(frame['arrays']['rgb']).save(image_path)
        data_path = self.directory / f'{prefix}_rgbd.npz'
        temporary = data_path.with_suffix('.part')
        try:
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, **frame['arrays'])
            temporary.replace(data_path)
        finally:
            temporary.unlink(missing_ok=True)
        record = dict(frame_id=frame['frame_id'], captured_at=frame['captured_at'],
                      calibration_sha256=self.camera.manifest['calibration_sha256'],
                      startup_stability=frame['startup_stability'],
                      sensor_metadata=frame['sensor_metadata'],
                      rgb_file=image_path.name, rgbd_file=data_path.name)
        atomic_json(self.directory / f'{prefix}_frame.json', record)
        return record

    def wait_for_camera(self):
        try:
            frame = self.wait(self.camera.latest_stable,
                              'Waiting for stable D405 RGB-D; keep the scene stationary', timeout=30)
        except TimeoutError as exc:
            last = self.camera.latest()
            record = self.save_camera_frame(last, 'camera_unstable') if last is not None else None
            self.log('camera_not_stable', last_frame=record)
            raise RuntimeError('D405 RGB-D did not stabilize within 30 seconds. '
                               f'Last-frame diagnostics: {self.directory}; no vision initialization was submitted.') from exc
        record = self.save_camera_frame(frame, 'initial')
        self.log('camera_stable', **record)
        print(f"D405 stable RGB-D: frame {frame['frame_id']}; "
              f"initial image: {self.directory / 'initial_rgb.png'}", flush=True)
        return frame

    def startup(self):
        from .robot import Robot
        from .kinematics import Validator
        self.camera = D405(self.args.calibration)
        self.camera.start()
        self.pad = CupPad(self.args.device).__enter__()
        self.robot = Robot(live=self.args.live)
        frame = self.wait_for_camera()
        self.mapping = input_mapping(frame['arrays']['T_base_camera'])
        snapshot = self.robot.snapshot()
        controller_health = self.robot.check_controller(state=snapshot) if self.args.live else None
        self.validator = Validator(snapshot, self.bounds_min, self.bounds_max)
        manifest_bytes = (Path(__file__).resolve().parents[2]/'docker/cups-models.json').read_bytes()
        model_manifest = json.loads(manifest_bytes)
        atomic_json(self.directory/'session.json', dict(baseline_commit=BASELINE_COMMIT, task=self.task,
                    mode='check' if self.args.check else ('live' if self.args.live else 'preview'),
                    requires_lb=False, input_policy='neutral_stick_then_direct_a_confirm_v1',
                    replan_button='B', grasp_completion_policy='manual_verification_no_auto_release_v1',
                    stick_speed_m_s=self.stick_speed,
                    capture_speed_m_s=CAPTURE_SPEED,
                    capture_turn_speed_rad_s=CAPTURE_TURN_SPEED,
                    controller_health=controller_health,
                    camera=self.camera.manifest, cups_fixed_per_attempt=self.cups_fixed_per_attempt,
                    initial_frame=frame_payload(frame), camera_startup=frame['startup_stability'],
                    bounds_min=self.bounds_min.tolist(), bounds_max=self.bounds_max.tolist(),
                    keypoint_min_z_m=self.keypoint_min_z,
                    urdf_sha256=self.validator.urdf_sha256,
                    expected_model_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                    model_sources=model_manifest['sources'], expected_models=model_manifest['models'],
                    input_mapping_base_xy=self.mapping.tolist()))
        self.log('startup', robot_frame=snapshot['frame'], calibration=self.camera.manifest,
                 gamepad=self.pad.name, fk_errors=self.validator.fk_errors, requires_lb=False,
                 stick_speed_m_s=self.stick_speed,
                 capture_speed_m_s=CAPTURE_SPEED,
                 capture_turn_speed_rad_s=CAPTURE_TURN_SPEED,
                 controller_health=controller_health,
                 input_policy='neutral_stick_then_direct_a_confirm_v1')
        return frame

    def check(self, frame):
        checks = {}
        interfaces = self.robot.interfaces()
        if not interfaces['ready']:
            atomic_json(self.directory/'checks.json', dict(passed=False, interfaces=interfaces,
                                                         robot_commands_sent=False))
            raise RuntimeError('Required ROS/gripper interfaces are not ready: ' + json.dumps(interfaces))
        checks['interfaces'] = interfaces
        for name, client in [('vision', self.vision), ('grasp', self.grasp)]:
            checks[name] = self.exchange(client, 'check', status=f'Checking {name} models and CUDA')['payload']
        config = self.vision_config()
        segmented = self.exchange(self.vision, 'segment', frame_payload(frame, config=config), frame['arrays'],
                                  'Checking actual SAM segmentation on D405')
        # This device/model smoke check deliberately exercises all masks without API access.
        proposal = self.propose(segmented, [m['mask_id'] for m in segmented['payload']['masks']],
                                'Checking DINO proposals; task mask selection is not tested')
        checks['task_mask_selection'] = dict(tested=False, reason='Device/model check does not call VLM APIs')
        checks['semantic_selection'] = dict(tested=False, reason='Device/model check does not call VLM APIs')
        members = proposal['payload']['mask_members']
        mask, keys = next(((int(mask), keys) for mask, keys in members.items() if keys), (None, None))
        if mask is None:
            raise RuntimeError('No valid-depth mask/keypoint available for actual tracking check')
        chosen = [keys[0]]
        self.exchange(self.vision, 'initialize', frame_payload(frame, ids=chosen, mask_ids=[mask]),
                      status='Initializing one observed mask for tracking check')
        newer = self.wait(lambda: (f if (f := self.camera.latest()) is not None
                                   and f['frame_id'] > frame['frame_id'] else None), 'Waiting for next RGB-D')
        tracked = self.exchange(self.vision, 'track', frame_payload(newer), newer['arrays'],
                                'Checking actual Cutie/DINO tracking')
        sample = observation(newer, tracked, chosen)
        check_names = [f'check_mask_{mask}']
        context = self.begin_detection(sample, ids=chosen, names=check_names)
        detected = self.wait(self.grasp.poll, 'Checking full GraspNet inference')
        self.validate_detection(newer, detected)
        rows = detected['arrays']['rows']
        self.future(self.prepare_detected, sample, detected, chosen, check_names, True,
                    status='Recording grasp stages; no robot feasibility or motion in --check')
        checks.update(camera=self.camera.manifest, robot_fk=self.validator.fk_errors,
                      tracked_ids=chosen, grasp_rows=int(len(rows)), cloud=context,
                      grasp_diagnostics=detected['payload']['diagnostics'],
                      robot_commands_sent=False, physical_grasp_validated=False)
        atomic_json(self.directory/'checks.json', checks)
        print(json.dumps(checks, indent=2), flush=True)

    def prepare(self, sample, rows, diagnostics=None):
        from .grasp_selection import select_grasps
        from .kinematics import Validator
        # Re-read actual q/F_T_EE immediately before checking endpoint reachability.
        snapshot = self.robot.snapshot()
        if diagnostics is not None:
            from .grasp_diagnostics import json_safe
            diagnostics['robot_snapshot'] = json_safe(snapshot)
        rate, selection = self.grasp_rules(sample, snapshot)
        validator = Validator(snapshot, self.bounds_min, self.bounds_max)
        validator.rate = rate
        if diagnostics is not None:
            diagnostics['validator_urdf_sha256'] = validator.urdf_sha256
        grasps = select_grasps(rows, sample['frame']['arrays'], sample['masks'], sample.get('ids', self.ids),
                              sample['points'], validator, object_names=sample.get('names', self.names),
                              diagnostics=diagnostics, **selection)
        return grasps

    def grasp_rules(self, sample, snapshot):
        """An extra rating of feasible hand poses and extra selection options; none by default."""
        return None, {}

    def prepare_detected(self, sample, detected, ids=None, names=None, check_only=False):
        """Persist matching/validation evidence on the existing preparation thread."""
        from .grasp_diagnostics import load_evidence, stage_memberships, save_candidate_image, save_selection
        self.validate_detection(sample['frame'], detected)
        ids = sample.get('ids', self.ids) if ids is None else ids
        names = sample.get('names', self.names) if names is None else names
        directory, inference, stages, source = load_evidence(self.directory, sample, detected)
        report = dict(source, schema_version=1, diagnostic_id=directory.name, status='analyzing',
                      ids=list(ids), object_names=list(names), inference_counts=inference['counts'],
                      validation_tested=False, selection={},
                      nonfinite_measurements='Stored as null; numeric arrays retain original values.')
        try:
            report['stage_surface_matching'] = stage_memberships(sample, stages, ids, names)
            final = report['stage_surface_matching']['final_rows']
            save_candidate_image(directory, sample, detected['arrays']['rows'], final, names)
            print('GraspNet final surface matches: ' + ', '.join(
                f"{cup['object_name']}={cup['accepted_count']}" for cup in final['cups']) +
                f'; diagnostics: {directory}', flush=True)
            if check_only:
                report['status'] = 'check_only'
                return report  # The asynchronous wait uses None to mean pending.
            report['selection_attempted'] = True
            grasps = self.prepare(sample, detected['arrays']['rows'], diagnostics=report['selection'])
            report.update(status='selected', selected_grasps=grasps)
            return grasps
        except Exception as exc:
            report.update(status='error', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            report['validation_tested'] = bool(report['selection'].get('validator_call_order'))
            save_selection(directory, report)

    def grasp_sample(self, sample):
        """The objects of this view that grasps are generated for, or None to wait for another view."""
        return sample if usable_observation(sample) else None

    @staticmethod
    def validate_detection(frame, detected):
        if any(detected['payload'].get(k) != frame[k] for k in ('frame_id', 'captured_at')):
            raise ValueError('GraspNet result belongs to a different source snapshot')

    def begin_detection(self, sample, ids=None, names=None):
        from .grasp_selection import GENERATION_RANGES_M, build_cloud, generation_masks
        from .grasp_diagnostics import rgbd_digest
        if not usable_observation(sample):
            raise ValueError('Every original object needs a valid point and mask/depth before grasp generation')
        cloud, context = build_cloud(sample['frame']['arrays'], sample['masks'], self.bounds_min, self.bounds_max)
        generation = generation_masks(cloud, sample['frame']['arrays'], sample['masks'])
        context = dict(context, generation_ranges_m=list(GENERATION_RANGES_M),
                       generation_point_counts=generation.sum(axis=1).tolist())
        self.detection_count += 1
        diagnostic_id = f"{'check' if self.args.check else 'attempt'}-{self.detection_count:04d}"
        ids = sample.get('ids', self.ids) if ids is None else ids
        names = sample.get('names', self.names) if names is None else names
        payload = frame_payload(sample['frame'], diagnostic_id=diagnostic_id,
                                frame_sha256=rgbd_digest(sample['frame']), ids=list(ids), object_names=list(names),
                                context=context, bounds_min=self.bounds_min.tolist(), bounds_max=self.bounds_max.tolist(),
                                calibration_sha256=self.camera.manifest['calibration_sha256'],
                                mode='check' if self.args.check else ('live' if self.args.live else 'preview'))
        arrays = dict(sample['frame']['arrays'], cloud=cloud, generation_masks=generation,
                      masks=sample['masks'], points=sample['points'])
        self.grasp.submit('detect', payload, arrays)
        self.status = 'Generating fixed grasps for ' + ', '.join(names)
        self.log('detection_started', frame_id=sample['frame']['frame_id'], context=context,
                 diagnostic_directory=f'grasp-diagnostics/{diagnostic_id}')
        return context

    def install_grasps(self, sample, grasps):
        from .control import Controller
        first = self.controller is None
        requested_at = self.replan_requested_at
        if not first:
            if (requested_at is None or sample['frame']['captured_at'] <= requested_at
                    or sample['frame']['frame_id'] <= self.replan_frame_id):
                raise RuntimeError('Manual replan requires a frame captured after B was pressed')
            if [g.get('keypoint_index') for g in grasps] != self.ids:
                raise ValueError('Manual replan changed the original keypoint identities')
        # Only the original pre-motion opening may still be pending. Replanning
        # after closure never arms an automatic release on the next stick/A.
        ensure_open = self.args.live and (first or self.controller._needs_open)
        self.controller = Controller(grasps, self.weights, sample['frame']['arrays']['T_base_camera'][:3, 0],
                                     ensure_open=ensure_open, stick_speed=self.stick_speed)
        self.pad.gate = InputGate()
        self.handle = None
        self.replan_requested_at = self.replan_hold_pose = None
        self.replan_frame_id = None
        self.grasps = grasps
        self.grasp_retry_frame = None
        self.grasp_retry_after = self.grasp_retry_due = 0.
        self.grasp_retry_message = None
        self.attempt += 1
        atomic_json(self.directory/f'attempt-{self.attempt}.json', dict(frame_id=sample['frame']['frame_id'],
                    captured_at=sample['frame']['captured_at'], ids=self.ids, weights=self.weights, grasps=grasps,
                    trigger='initialization' if first else 'B', replan_requested_at=requested_at))
        self.status = (f'Ready: center stick; A captures within {CAPTURE_RADIUS_M*100:g} cm; '
                       'B refreshes poses; LB unused')
        frame_id = sample['frame']['frame_id']
        self.announce(f'READY: feasible grasp set installed; attempt={self.attempt}; '
                      f'grasp_generation={self.detection_count}; frame={frame_id}; objects={len(grasps)}. '
                      'Center stick once; A confirms capture; B refreshes poses.',
                      event='candidates_ready', attempt=self.attempt,
                      grasp_generation=self.detection_count, frame_id=frame_id,
                      trigger='initialization' if first else 'B', replan_requested_at=requested_at)

    def request_replan(self, snapshot, feedback):
        """B requests perception only; never overlap a capture/gripper action."""
        phase = self.controller.phase
        action_finished = (self.handle is None or (feedback is not None
            and feedback.get('status') in ('succeeded', 'failed', 'cancelled') and not feedback.get('error')))
        if (self.replan_requested_at is not None
                or phase not in ('approach', 'grasp_complete', 'capture_stopped')
                or not action_finished):
            self.announce(f'B ignored: {phase}; wait for the current action to finish.',
                          event='replan_ignored', phase=phase)
            return False
        self.replan_requested_at = time.monotonic()
        self.replan_hold_pose = np.asarray(snapshot['pose'], dtype=float).copy()
        self.replan_frame_id = self.sample['frame']['frame_id']
        self.controller.phase = 'replanning'
        self.grasps = []  # Do not display obsolete candidates as usable targets.
        self.grasp_retry_frame = None
        self.grasp_retry_after = self.grasp_retry_due = 0.
        self.grasp_retry_message = None
        self.status = 'B: waiting for fresh tracked RGB-D; holding position; no gripper command'
        self.announce(self.status, event='replan_requested', previous_phase=phase,
                      requested_at=self.replan_requested_at,
                      previous_frame_id=self.sample['frame']['frame_id'],
                      hold_pose=self.replan_hold_pose, robot_gripper_command_sent=False)
        return True

    def finish_generation(self, sample, grasps, error=None, stage='selection'):
        """Use the outcome of one grasp generation; return whether grasps were installed."""
        if error is not None:
            self.schedule_grasp_retry(sample, error, stage)
            return False
        self.install_grasps(sample, grasps)
        return True

    def schedule_grasp_retry(self, sample, error, stage):
        """Only a missing feasible set is recoverable; infrastructure errors propagate."""
        self.grasp_retry_count += 1
        self.grasp_retry_frame = frame_payload(sample['frame'])
        self.grasp_retry_after = time.monotonic()
        self.grasp_retry_due = self.grasp_retry_after + GRASP_RETRY_DELAY_SECONDS
        self.grasp_retry_message = (f'No feasible grasp (failure {self.grasp_retry_count}): {error}; '
                                    'retrying with fresh tracked RGB-D; Q/Esc to stop')
        self.status = self.grasp_retry_message
        print(self.status, flush=True)
        self.log('grasp_retry_scheduled', failure=self.grasp_retry_count, stage=stage,
                 reason=str(error), **self.grasp_retry_frame,
                 retry_after=self.grasp_retry_after, delay_seconds=GRASP_RETRY_DELAY_SECONDS,
                 diagnostic_directory=(f'grasp-diagnostics/attempt-{self.detection_count:04d}'
                                       if stage == 'selection' else None))

    def grasp_retry_ready(self, sample):
        frame = sample['frame']
        failed = self.grasp_retry_frame
        return (self.grasp_sample(sample) is not None and time.monotonic() >= self.grasp_retry_due
                and (failed is None or (frame['frame_id'] > failed['frame_id']
                     and frame['captured_at'] > max(failed['captured_at'], self.grasp_retry_after))))

    def next_grasp_observation(self):
        """Initial planning only: keep preview/input alive while tracking fresh frames.

        The manual replan path uses loop() instead, so robot hold targets never wait
        for tracking, GraspNet, IK, or this retry delay.
        """
        while True:
            previous = self.sample['frame']

            def next_frame():
                frame = self.camera.latest()
                now = time.monotonic()
                if frame is None or now-frame['captured_at'] > 1.:
                    raise RuntimeError('D405 stream is stale during grasp preparation')
                if self.robot.snapshot()['age'] > .2:
                    raise RuntimeError('Measured Franka state is stale during grasp preparation')
                if (now >= self.grasp_retry_due and frame['frame_id'] > previous['frame_id']
                        and frame['captured_at'] > max(previous['captured_at'], self.grasp_retry_after)):
                    return frame
                return None

            frame = self.wait(next_frame, self.grasp_retry_message or 'Waiting for valid tracked RGB-D')
            tracked = self.exchange(self.vision, 'track', frame_payload(frame), frame['arrays'],
                                    'Tracking original objects for grasp generation')
            self.sample = self.bind_observation(frame, tracked)
            if self.grasp_retry_ready(self.sample):
                return self.sample

    def plan_initial_grasps(self):
        while True:
            if not self.grasp_retry_ready(self.sample):
                self.next_grasp_observation()
            stage, sample = 'cloud', self.grasp_sample(self.sample)
            try:
                self.begin_detection(sample)
                stage = 'selection'
                detected = self.wait(self.grasp.poll, self.status)
                grasps = self.future(self.prepare_detected, sample, detected,
                                     status='Checking FR3 endpoint IK')
            except NoFeasibleGraspError as error:
                installed = self.finish_generation(sample, None, error, stage)
            else:
                installed = self.finish_generation(sample, grasps)
            if installed:
                return

    def vision_config(self):
        """Perception limits: the commanded XY workspace with its own lower height."""
        return dict(bounds_min=[*self.bounds_min[:2].tolist(), self.keypoint_min_z],
                    bounds_max=self.bounds_max.tolist())

    def select_semantics(self, proposal, api_config):
        from .semantic import select_cups
        return self.future(select_cups, proposal['payload'], proposal['arrays'], self.directory,
                           api_config, status='Selecting black cylinder keypoint and semantic prior')

    def measured_shapes(self):
        """Objects whose whole shape the vision worker measures in every frame."""
        return None

    def tracking_selection(self, selected):
        return self.ids, [s['mask_id'] for s in selected]

    def bind_observation(self, frame, response):
        return observation(frame, response, self.ids)

    def compute_target(self, state, snapshot, feedback, period):
        return self.controller.step(state['stick'], state['a_pressed'] and self.args.live,
                                    state['enabled'], snapshot, feedback)

    def initialize(self, frame):
        from .mask_selection import select_task_masks
        config = self.vision_config()
        api_config = load_api_config(self.args.api_config)
        start = time.monotonic()
        segmented = self.exchange(self.vision, 'segment', frame_payload(frame, config=config), frame['arrays'],
                                  'SAM segmentation; keep scene stationary during initialization')
        self.log('segmentation_ready', frame_id=frame['frame_id'],
                 mask_count=len(segmented['payload']['masks']), duration_seconds=time.monotonic()-start)
        start = time.monotonic()
        mask_ids = self.future(select_task_masks, self.task, segmented['payload'], segmented['arrays'],
                               self.directory, api_config, status='Selecting task-relevant masks')
        self.log('task_masks_selected', task=self.task, frame_id=frame['frame_id'], mask_ids=mask_ids,
                 duration_seconds=time.monotonic()-start)
        print(f"Task mask selection: retained {len(mask_ids)}/{len(segmented['payload']['masks'])} masks; "
              f"details: {self.directory / 'mask_selection.json'}", flush=True)
        start = time.monotonic()
        proposal = self.propose(segmented, mask_ids, 'Generating keypoints inside task-relevant masks')
        self.log('keypoints_ready', frame_id=frame['frame_id'],
                 candidate_count=len(proposal['payload']['candidates']), duration_seconds=time.monotonic()-start)
        start = time.monotonic()
        selected = self.select_semantics(proposal, api_config)
        self.log('semantics_ready', frame_id=frame['frame_id'], selected_count=len(selected),
                 selected_keypoint_ids=[item['keypoint_index'] for item in selected],
                 duration_seconds=time.monotonic()-start)
        self.ids = [item['keypoint_index'] for item in selected]
        self.names = [item['object_name'] for item in selected]
        self.weights = [item['weight'] for item in selected]
        track_ids, track_masks = self.tracking_selection(selected)
        initialized = self.exchange(self.vision, 'initialize',
                                    frame_payload(frame, ids=track_ids, mask_ids=track_masks,
                                                  shapes=self.measured_shapes()),
                                    status='Initializing persistent object identity')
        self.sample = self.bind_observation(frame, initialized)
        self.plan_initial_grasps()

    def propose(self, segmented, mask_ids, status):
        """Reuse the worker's frozen SAM snapshot, never a newer preview frame."""
        payload = segmented['payload']
        response = self.exchange(self.vision, 'propose', dict(
            frame_id=payload['frame_id'], captured_at=payload['captured_at'],
            frame_sha256=payload['frame_sha256'], selected_mask_ids=mask_ids), status=status)
        proposal, arrays = response['payload'], response['arrays']
        diagnostics = proposal['keypoint_diagnostics']
        for key in ('frame_id', 'captured_at', 'frame_sha256'):
            if proposal[key] != payload[key] or diagnostics[key] != payload[key]:
                raise ValueError('Keypoint diagnostics do not match the frozen segmentation frame')
        # Persist before Astra, including --check and empty proposals. IPC arrays are transient.
        from PIL import Image
        files = dict(raw_candidates_image='raw_keypoints.png',
                     merged_candidates_image='numbered_keypoints.png')
        Image.fromarray(arrays['raw_numbered_rgb']).save(self.directory/files['raw_candidates_image'])
        Image.fromarray(arrays['numbered_rgb']).save(self.directory/files['merged_candidates_image'])
        report = dict(diagnostics, files=files, mask_members=proposal['mask_members'],
                      task_mask_selection_tested=not self.args.check)
        atomic_json(self.directory/'keypoint_diagnostics.json', report)
        counts = diagnostics['counts']
        dropped = diagnostics.get('dropped_part_masks', [])
        self.log('keypoint_proposal_diagnostics', frame_id=payload['frame_id'],
                 counts=counts, effective_config=diagnostics['effective_config'],
                 clustering=diagnostics.get('clustering'), selected_mask_ids=mask_ids,
                 sampled_mask_ids=diagnostics.get('sampled_mask_ids'), dropped_part_masks=dropped,
                 report='keypoint_diagnostics.json')
        if dropped:
            print('Part masks not sampled again: ' + ', '.join(
                f"M{item['mask_id']} inside M{item['inside_mask_id']}" for item in dropped), flush=True)
        print(f"Keypoints: {counts['raw_candidates']} before merge -> "
              f"{counts['merged_candidates']} for Astra; "
              f"diagnostics: {self.directory / 'keypoint_diagnostics.json'}", flush=True)
        if not proposal['candidates']:
            raise ValueError('SAM proposals contain no valid workspace keypoints; '
                             'see keypoint_diagnostics.json for depth/workspace filtering')
        return response

    def loop(self):
        self.loop_started_at = time.monotonic()
        self.runtime_location = 'control_loop'
        self.announce('LIVE control loop entered; first pose publication pending.' if self.args.live else
                      'PREVIEW control loop entered; robot output disabled.',
                      event='control_loop_started', live=self.args.live)
        pending_frame = None
        detection_sample = detection_future = selection_future = None
        period = .02
        previous_tick = None
        while True:
            started = time.monotonic()
            self.control_trace.begin_tick(started, time.time(),
                None if previous_tick is None else started-previous_tick)
            self.control_trace.update(location='control_watchdog', phase=self.controller.phase)
            if self.args.live and previous_tick is not None and started-previous_tick > .2:
                raise RuntimeError('Control loop missed the controller watchdog interval')
            previous_tick = started
            self.control_trace.update(location='read_input')
            state = self.pad.read()
            self.control_trace.update(input=state, location='read_robot_state')
            snapshot = self.robot.snapshot()
            self.control_trace.update(robot_snapshot=snapshot)
            if snapshot['age'] > .2:
                from .robot import RobotStateError
                raise RobotStateError(snapshot, ('state_stale',))
            if self.args.live:
                self.control_trace.update(location='check_controller')
                self.control_trace.update(controller_health=self.robot.check_controller(state=snapshot))
            self.control_trace.update(location='read_camera')
            frame = self.camera.latest()
            if frame is not None:
                self.control_trace.update(camera=dict(frame_id=frame['frame_id'],
                    captured_at=frame['captured_at'], age=started-frame['captured_at']))
            if frame is None or started-frame['captured_at'] > 1.:
                raise RuntimeError('D405 stream is stale; stopped sending targets')
            self.control_trace.update(location='gripper_feedback')
            feedback = self.robot.gripper_poll(self.handle) if self.handle is not None else None
            self.control_trace.update(gripper_feedback=feedback, location='compute_target')
            if state.get('b_pressed'):
                self.request_replan(snapshot, feedback)
            if self.replan_requested_at is not None:
                self.result = dict(pose=self.replan_hold_pose.copy(), gripper=None,
                                   phase='replanning', selected=None, locked=None,
                                   confidence=np.asarray(self.weights).copy(),
                                   capture_state=None, event=None, error=None)
            else:
                self.result = self.compute_target(state, snapshot, feedback, period)
            route = getattr(getattr(self.controller, 'core', None), 'capture_route', None)
            self.control_trace.update(result=self.result, phase=self.result['phase'],
                                      route_stage=getattr(route, 'stage', None))
            if self.result['phase'] == 'fault':
                raise RuntimeError(self.result.get('error') or 'Cup controller fault')
            command = self.result['gripper']
            if self.args.live:
                pose = self.result['pose']
                if self.result['phase'] == 'approach' and not state['enabled']:
                    pose = snapshot['pose']
                self.control_trace.update(location='validate_target', effective_target=pose)
                if (np.any(pose[:3] < self.bounds_min) or np.any(pose[:3] > self.bounds_max)):
                    raise RuntimeError('Target is outside the configured Franka workspace')
                self.control_trace.update(location='publish_target')
                self.control_trace.target_attempt(pose, time.monotonic())
                self.robot.send_pose(pose)
                published_at = time.monotonic()
                self.control_trace.target_published(published_at)
                if self.first_target_published_at is None:
                    self.first_target_published_at = published_at
                    self.announce('First pose publication returned; robot execution is not confirmed by this message.',
                                  event='first_target_published', phase=self.result['phase'],
                                  publication_semantics='publisher_returned_only; not_robot_acceptance_or_execution')
                if command:
                    self.control_trace.update(location='gripper_command', gripper_submitted=False)
                    if command['kind'] == 'cancel':
                        if self.handle is not None:
                            self.robot.gripper_cancel(self.handle)
                            self.control_trace.update(gripper_submitted=True)
                    else:
                        if self.handle is not None and (feedback is None or feedback['status'] == 'pending'):
                            raise RuntimeError('Refusing overlapping gripper commands')
                        self.handle = self.robot.gripper_start(command['kind'], width=command['width'],
                                                               force=command.get('force', 20.))
                        self.control_trace.update(gripper_submitted=True)
            elif state['a_pressed']:
                self.log('preview_a', capture_state=self.result['capture_state'], robot_commands_sent=False)
            event_key = (self.result['phase'], self.result.get('event'), self.result.get('error'))
            if self.last_logged != event_key:
                from .grasp_diagnostics import json_safe
                self.log('state', phase=self.result['phase'], transition=self.result.get('event'),
                         error=self.result.get('error'), selected=self.result['selected'],
                         gripper_feedback=json_safe(feedback), gripper_command=command,
                         grasp_verification='manual')
                self.last_logged = event_key
            if self.last_announced_phase != self.result['phase']:
                self.announce(f'Phase: {self.last_announced_phase or "preparing"} -> {self.result["phase"]}')
                self.last_announced_phase = self.result['phase']
            self.status = self.result.get('error') or self.result['phase']
            if self.result['phase'] == 'grasp_complete':
                self.status = 'Gripper action finished; judge grasp manually; B refreshes poses; no auto release'
            elif self.result['phase'] == 'capture_stopped':
                self.status = 'Capture stopped; no auto release; B refreshes poses'
            self.control_trace.update(location='poll_workers')
            tracked = self.vision.poll()
            if tracked is not None:
                self.sample = self.bind_observation(pending_frame, tracked)
                pending_frame = None
            if detection_future is not None and detection_future.done():
                try:
                    detection_future.result()
                except NoFeasibleGraspError as error:
                    self.finish_generation(detection_sample, None, error, 'cloud')
                    detection_sample = None
                detection_future = None
            detected = self.grasp.poll() if detection_future is None else None
            if detected is not None:
                self.validate_detection(detection_sample['frame'], detected)
                selection_future = self.pool.submit(self.prepare_detected, detection_sample, detected)
            if selection_future is not None and selection_future.done():
                try:
                    grasps = selection_future.result()
                except NoFeasibleGraspError as error:
                    self.finish_generation(detection_sample, None, error)
                else:
                    self.finish_generation(detection_sample, grasps)
                detection_sample = selection_future = None
            if (self.replan_requested_at is not None and detection_sample is None
                    and self.sample['frame']['captured_at'] > self.replan_requested_at
                    and self.sample['frame']['frame_id'] > self.replan_frame_id
                    and self.grasp_retry_ready(self.sample) and not self.vision.busy):
                detection_sample = self.grasp_sample(self.sample)
                # Full-resolution cloud building, hashing and IPC copies must
                # not interrupt the 50 Hz holding target stream during B refresh.
                detection_future = self.pool.submit(self.begin_detection, detection_sample)
            # Grasp generation and continuous tracking share a GPU but never overlap.
            if (detection_sample is None and not self.vision.busy
                    and frame['frame_id'] > self.sample['frame']['frame_id']):
                pending_frame = frame
                self.vision.submit('track', frame_payload(frame), frame['arrays'])
            if self.replan_requested_at is not None:
                self.status = ('Checking FR3 endpoint IK' if selection_future is not None else
                               'Preparing fresh cloud for GraspNet' if detection_future is not None else
                               'Generating fixed grasps for this attempt' if detection_sample is not None else
                               self.grasp_retry_message or 'B: waiting for fresh tracked RGB-D; holding position')
            self.control_trace.update(location='render')
            # Cloud building and IK run on a Python thread that slows every drawing
            # call down. The picture pauses for them so the holding target does not.
            if detection_future is None and selection_future is None:
                self.show(frame, state)
            self.camera.latest()  # Surface capture-thread errors even if rendering is disabled.
            time.sleep(max(0., period-(time.monotonic()-started)))

    def remember_failure(self, error):
        # Capture clocks now; defer serialization/disk I/O until robot cleanup.
        self.failure = (error, time.monotonic(), time.time())

    def save_failure(self):
        if self.failure is None:
            return
        error, now, wall_time = self.failure
        try:
            report = self.control_trace.failure(error, now, wall_time)
            report.update(live=self.args.live, status=self.status, baseline_commit=BASELINE_COMMIT,
                          stick_speed_m_s=self.stick_speed,
                          capture_speed_m_s=CAPTURE_SPEED,
                          capture_turn_speed_rad_s=CAPTURE_TURN_SPEED,
                          grasp_generation=self.detection_count,
                          elapsed_s=max(0., now-self.started_at),
                          execution_stage='initialization' if self.loop_started_at is None else 'control_loop',
                          control_loop_elapsed_s=(None if self.loop_started_at is None else
                                                  max(0., now-self.loop_started_at)),
                          since_first_target_publish_s=(None if self.first_target_published_at is None else
                                                        max(0., now-self.first_target_published_at)))
            last_tick = report['history'][-1] if report['history'] else {}
            report['failure_phase'] = last_tick.get('phase') or getattr(self.controller, 'phase', None)
            report['failure_location'] = last_tick.get('location', self.runtime_location)
            output = ('no pose publications returned' if report['target_publish_count'] == 0 else
                      'publication returns only; robot execution is not confirmed')
            since_publication = report['since_first_target_publish_s']
            since_publication = 'not_started' if since_publication is None else f'{since_publication:.3f}'
            print(f'[daniel-cups +{report["elapsed_s"]:.2f}s] STOP: '
                  f'stage={report["execution_stage"]}; phase={report["failure_phase"]}; '
                  f'location={report["failure_location"]}; '
                  f'status={report["status"]}; '
                  f'targets_attempted={report["target_attempt_count"]}; '
                  f'targets_published={report["target_publish_count"]} ({output}); '
                  f'since_first_publication_s={since_publication}',
                  file=sys.stderr, flush=True)
            if report['controller_error'] is not None:
                print(f'Controller failure: {report["controller_error"]}', file=sys.stderr, flush=True)
            exact = report['robot_snapshot']
            if exact is not None:
                print(f'Robot guard sample: age_s={exact.get("age")}; mode={exact.get("robot_mode")}; '
                      f'errors={exact.get("errors")}', file=sys.stderr, flush=True)
            atomic_json(self.directory/'fault.json', report)
            self.log('error', error=f'{type(error).__name__}: {error}', fault_file='fault.json',
                     failure_time=now, failure_wall_time=wall_time,
                     elapsed_s=report['elapsed_s'], execution_stage=report['execution_stage'],
                     failure_phase=report['failure_phase'], failure_location=report['failure_location'],
                     target_attempt_count=report['target_attempt_count'],
                     target_publish_count=report['target_publish_count'])
            print(f'Failure diagnostics: {self.directory / "fault.json"}', file=sys.stderr, flush=True)
        except Exception as diagnostic_error:
            # A full disk must not mask the original fault or interrupt cleanup.
            print(f'Could not save failure diagnostics: {diagnostic_error}', file=sys.stderr, flush=True)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for label, resource in [('robot', self.robot), ('gamepad', self.pad), ('camera', self.camera),
                                ('vision_ipc', self.vision), ('grasp_ipc', self.grasp)]:
            if resource is not None:
                try:
                    resource.close()
                except Exception as error:
                    print(f'Cleanup {label}: {error}', file=sys.stderr, flush=True)
                    try:
                        self.log('cleanup_error', resource=label, error=str(error))
                    except Exception:
                        pass
            if label == 'robot':
                self.save_failure()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.recording.close()
        (self.directory/'stop').touch()
        self.events.close()
        if not self.args.headless:
            import cv2
            cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--api-config')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live', action='store_true')
    mode.add_argument('--check', action='store_true')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--insert', action='store_true', help='Use original VLM task planner with the default tube-into-cup instruction')
    parser.add_argument('--task', help='Task instruction for the VLM pick/insert planner; activates planning mode')
    parser.add_argument('--insertion-speed', type=float, help='Insertion cursor speed; defaults to --stick-speed')
    parser.add_argument('--device', default='/dev/input/js0')
    parser.add_argument('--stick-speed', type=validate_stick_speed, default=DEFAULT_STICK_SPEED,
                        metavar='MPS', help='Joystick target progression in (0, 0.14] m/s (default: 0.01)')
    parser.add_argument('--bounds-min', nargs=3, type=float, default=[0., -.7, .02])
    parser.add_argument('--bounds-max', nargs=3, type=float, default=[.85, .7, .90])
    parser.add_argument('--keypoint-min-z', type=float, default=DEFAULT_KEYPOINT_MIN_Z, metavar='M',
                        help='Lowest base Z for keypoint candidates (default: -0.03); never lowers commanded poses')
    args = parser.parse_args(argv)
    args.headless = args.headless or args.check
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    if args.insert or args.task:
        from .insertion_runtime import InsertionExperiment
        experiment = InsertionExperiment(args)
    else:
        experiment = Experiment(args)
    try:
        frame = experiment.startup()
        if args.check:
            experiment.check(frame)
        else:
            experiment.initialize(frame)
            experiment.loop()
        return 0
    except KeyboardInterrupt:
        print('Cup experiment stopped; no automatic release or recovery.', flush=True)
        return 130
    except Exception as error:
        experiment.remember_failure(error)
        print(f'Cup experiment stopped: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        return 1
    finally:
        experiment.close()


if __name__ == '__main__':
    raise SystemExit(main())
