"""Connect the existing grasp entry to the existing held-object insertion control."""
from collections import deque
import time
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .run import Experiment, observation
from .input import InputGate
from .ipc import atomic_json
from .insertion import build_scene, InsertionControl
from .insertion_semantic import TASK, select_insertion_roles


def pose_distance(a, b):
    return (np.linalg.norm(np.asarray(a)[:3]-np.asarray(b)[:3]),
            (Rotation.from_quat(a[3:])*Rotation.from_quat(b[3:]).inv()).magnitude())


class InsertionExperiment(Experiment):
    """Only the handoff changes; grasp and insertion equations stay in their owners."""
    def __init__(self, args):
        super().__init__(args)
        self.task = getattr(args, 'task', None) or TASK
        self.plan_stages = []
        self.pending_b_cancel = False
        self.b_cancel_sent = False
        self.b_cancel_started = None
        self.b_hold = None
        self.roles = self.full_sample = self.insertion = None
        self.tracking_ids = []
        self.stage = 'grasp'
        self.insertion_requested_at = None
        self.insertion_hold = None
        self.insertion_message = ''
        self.pose_history = deque(maxlen=500)
        self.geometry_frames = deque(maxlen=3)
        self.last_geometry_frame = None
        self.last_geometry_stamp = None
        self.last_target_frame = None
        self.handoff_count = 0
        self.last_insertion_evidence_key = None
        speed = getattr(args, 'insertion_speed', None)
        self.insertion_speed = self.stick_speed if speed is None else float(speed)
        self.geometry = {}
        geometry_path = getattr(args, 'insertion_geometry', None)
        self.geometry_overrides = json.loads(Path(geometry_path).read_text()) if geometry_path else {}
        if not isinstance(self.geometry_overrides, dict):
            raise ValueError('Insertion geometry must be a JSON object')
        if not np.isfinite(self.insertion_speed) or not 0 < self.insertion_speed <= .14:
            raise ValueError('Insertion cursor speed must be in (0, .14] m/s')

    def vision_config(self):
        # Same sampler, more evidence for a tube axis and several rim points.
        return dict(super().vision_config(), num_candidates_per_mask=24,
                    min_dist_bt_keypoints=.008, visual_tracking=True)

    def select_semantics(self, proposal, api_config):
        self.roles = self.future(select_insertion_roles, proposal['payload'], proposal['arrays'],
                                 self.directory, api_config, self.task,
                                 status='VLM planning task stages, tube roles and cup preferences')
        self.plan_stages = list(self.roles['stages'])
        if self.plan_stages not in (['pick'], ['pick', 'insert']):
            raise ValueError('Unsupported compiled VLM stage sequence')
        atomic_json(self.directory/'compiled-plan.json', dict(task=self.task, stages=self.plan_stages,
                    plan=self.roles['plan'], tube=self.roles['tube'], cups=self.roles['cups'],
                    source='VLM_validated_plan', baseline='master-thesis-workspace@7f1d398'))
        self.announce('VLM plan: ' + ' -> '.join(self.plan_stages), event='plan_accepted',
                      stages=self.plan_stages, tube=self.roles['tube'], cups=self.roles['cups'])
        self.tracking_ids = self.roles['ids']
        tube = self.roles['tube']
        return [dict(keypoint_index=tube['grasp_keypoint_id'], mask_id=tube['mask_id'],
                     weight=1., object_name='tube_01')]

    def tracking_selection(self, selected):
        return self.roles['ids'], self.roles['mask_ids']

    def bind_observation(self, frame, response):
        self.full_sample = observation(frame, response, self.tracking_ids)
        raw = np.asarray(response['arrays']['raw_points'])
        if raw.shape != self.full_sample['points'].shape:
            raise ValueError('Insertion raw keypoints do not match tracked identities')
        self.full_sample['raw_points'] = raw.copy()
        indexes = [self.tracking_ids.index(key) for key in self.ids]
        # Only the tube goes to GraspNet. Its context cloud still includes neighbours.
        return dict(frame=frame, points=self.full_sample['points'][indexes],
                    masks=self.full_sample['masks'][indexes])

    def check(self, frame):
        super().check(frame)
        self.announce('Insertion --check validates devices/models only; semantic roles, '
                      'grasp-to-insertion handoff and physical insertion are not tested.')

    def plan_initial_grasps(self):
        if 'insert' not in self.plan_stages:
            return super().plan_initial_grasps()
        from .insertion_geometry import estimate_tube_geometry
        estimate = estimate_tube_geometry(self.full_sample, self.roles, self.tracking_ids)
        self.geometry = {key: estimate[key] for key in ('tube_length_m', 'tube_radius_m')
                         if estimate.get(key) is not None}
        self.geometry.update(self.geometry_overrides)
        # Validate observed geometry before motion; unknown floors remain unknown.
        scene = build_scene(self.roles, self.tracking_ids, self.full_sample['raw_points'],
                            self.robot.snapshot()['pose'],
                            self.full_sample['frame']['arrays']['T_base_camera'][:3, 0], self.geometry)
        self.geometry.update(tube_length_m=scene['tube_length_m'],
                             tube_radius_m=scene['tube_radius_m'],
                             cup_inner_depths_m=scene['cup_inner_depths_m'])
        points = dict(zip(self.tracking_ids, self.full_sample['raw_points']))
        # Keep the original absolute floor measurement and its observation
        # provenance across grasping. A numeric depth override is not RGB-D.
        self.geometry['observed_floor_cache'] = {
            cup['object_name']: dict(xyz=points[cup['floor_keypoint_id']].tolist(),
                                    rim=scene['mouths'][index],
                                    frame=self.full_sample['frame']['frame_id'],
                                    captured_at=self.full_sample['frame']['captured_at'])
            for index, cup in enumerate(self.roles['cups'])
            if scene['floor_sources'][index] == 'observed_inner_floor'
        }
        atomic_json(self.directory/'initial-insertion-geometry.json', dict(
            frame_id=self.full_sample['frame']['frame_id'], geometry=self.geometry,
            visual_estimate=estimate, source='same_frame_keypoints_and_depth',
            manual_overrides=self.geometry_overrides, physical_accuracy_verified=False))
        super().plan_initial_grasps()

    def _accept_b_replan(self, snapshot, feedback):
        previous_stage = self.stage
        self.controller.phase = 'capture_stopped'
        self.controller.hold_pose = np.asarray(snapshot['pose']).copy()
        if getattr(self.controller, 'core', None) is not None:
            self.controller.core.cancel_capture()
        accepted = super().request_replan(snapshot, feedback)
        if accepted:
            self.stage = 'grasp'
            self.insertion = None
            self.geometry_frames.clear()
            self.insertion_requested_at = None
            self.pending_b_cancel = self.b_cancel_sent = False
            self.log('plan_grasp_recomputed', previous_stage=previous_stage,
                     stages=self.plan_stages, vlm_repeated=False, robot_gripper_command_sent=False)
        return accepted

    def request_replan(self, snapshot, feedback):
        if self.replan_requested_at is not None or self.pending_b_cancel:
            return False
        if self.controller.phase == 'fault':
            return False
        # Stop capture motion immediately. If a gripper action is still active,
        # cancel and await its terminal acknowledgement before replacing a goal.
        if self.handle is not None and (feedback is None or feedback.get('status') == 'pending'):
            self.pending_b_cancel = True
            self.b_cancel_sent = False
            self.b_cancel_started = time.monotonic()
            self.b_hold = np.asarray(snapshot['pose']).copy()
            self.announce('B: holding and waiting for gripper cancellation before GraspNet refresh.',
                          event='replan_waiting_cancel')
            return True
        if self.handle is not None and (feedback.get('error') or feedback.get('status') not in
                                        ('succeeded', 'failed', 'cancelled')):
            raise RuntimeError('B cannot replace an unconfirmed gripper action')
        return self._accept_b_replan(snapshot, feedback)

    def _request_insertion(self, snapshot):
        self.insertion_requested_at = time.monotonic()
        self.insertion_hold = np.asarray(snapshot['pose']).copy()
        self.stage = self.controller.phase = 'insertion_prepare'
        self.insertion = None
        self.geometry_frames.clear()
        self.last_geometry_frame = None
        self.last_geometry_stamp = None
        self.pad.gate = InputGate()
        self.insertion_message = 'Holding for fresh tube endpoints and cup rims; no extra A required'
        self.announce(self.insertion_message, event='insertion_handoff_started',
                      grasp_verification='operator_judges_no_automatic_empty_check',
                      robot_gripper_command_sent=False)

    def _prepare_insertion(self, snapshot):
        sample = self.full_sample
        if sample is None:
            return
        frame = sample['frame']
        if (frame['captured_at'] <= self.insertion_requested_at
                or (self.last_geometry_frame is not None and frame['frame_id'] <= self.last_geometry_frame)
                or (self.last_geometry_stamp is not None and frame['captured_at'] <= self.last_geometry_stamp)):
            return
        try:
            if not 0. <= time.monotonic()-frame['captured_at'] <= .25:
                raise ValueError('Waiting for a current RGB-D observation')
            self.last_geometry_frame = frame['frame_id']
            self.last_geometry_stamp = frame['captured_at']
            if not self.pose_history:
                raise ValueError('Waiting for a measured EE pose paired with RGB-D')
            paired = min(self.pose_history, key=lambda item: abs(item[0]-frame['captured_at']))
            if abs(paired[0]-frame['captured_at']) > .05:
                raise ValueError('Waiting for camera/EE measurements within 50 ms')
            distance, angle = pose_distance(paired[1], snapshot['pose'])
            if distance > .003 or angle > .02:
                raise ValueError('Keep the held tube stationary during handoff')
            scene = build_scene(self.roles, self.tracking_ids, sample['raw_points'], paired[1],
                                frame['arrays']['T_base_camera'][:3, 0], self.geometry)
            # Wait for repeated visible geometry after closure, not the old grasp frame.
            geometry = np.r_[scene['stem_bottom'], scene['stem_top'], np.ravel(scene['mouths'])]
            if self.geometry_frames and np.max(np.abs(geometry-self.geometry_frames[-1])) > .01:
                self.geometry_frames.clear()
            self.geometry_frames.append(geometry)
            if len(self.geometry_frames) < 3:
                self.insertion_message = f'Waiting for stable post-grasp geometry ({len(self.geometry_frames)}/3)'
                return
        except (ValueError, KeyError) as exc:
            self.geometry_frames.clear()
            message = str(exc)
            if message != self.insertion_message:
                self.announce('Insertion waiting: ' + message, event='insertion_geometry_unavailable',
                              frame_id=frame['frame_id'], reason=message)
            self.insertion_message = message
            return
        # Current pose stays within the stationary tolerance of the paired capture;
        # start the controller at its paired pose, not an arbitrary pre-grasp target.
        self.handoff_count += 1
        scene.update(frame_id=frame['frame_id'], captured_at=frame['captured_at'],
                     paired_robot_received_at=paired[0], confirmed_at=self.insertion_requested_at,
                     insertion_speed_m_s=self.insertion_speed,
                     handoff_trigger='gripper_action_finished_no_grasp_classification',
                     physical_grasp_validated=False)
        self.insertion = InsertionControl(scene, self.bounds_min, self.bounds_max, self.insertion_speed)
        atomic_json(self.directory/f'insertion-handoff-{self.handoff_count}.json', scene)
        self.log('insertion_geometry_ready', frame_id=frame['frame_id'],
                 paired_robot_received_at=paired[0], handoff=self.handoff_count,
                 cup_count=len(scene['cups']), robot_gripper_command_sent=False)
        self._activate_insertion()

    def _activate_insertion(self):
        self.stage = 'carry'
        self.controller.phase = self.insertion.core.phase
        self.last_target_frame = None
        self.last_insertion_evidence_key = None
        self.pad.gate = InputGate()
        self.announce('Carry ready: center stick, then steer using original RGBDTulipControl; '
                      'B recomputes grasps; gripper remains closed.', event='insertion_started',
                      handoff=self.handoff_count, robot_gripper_command_sent=False)

    def compute_target(self, state, snapshot, feedback, period):
        stamp = float(snapshot.get('received_at', time.monotonic()-snapshot['age']))
        self.pose_history.append((stamp, np.asarray(snapshot['pose']).copy()))
        if self.pending_b_cancel:
            status = (feedback or {}).get('status', 'pending')
            if status in ('succeeded', 'failed', 'cancelled') and not (feedback or {}).get('error'):
                self._accept_b_replan(snapshot, feedback)
                return dict(pose=self.replan_hold_pose.copy(), phase='replanning', gripper=None,
                            selected=None, confidence=None, locked=None, capture_state=None, error=None, event=None)
            if status != 'pending' or time.monotonic()-self.b_cancel_started > 5.:
                raise RuntimeError('Gripper cancellation not confirmed; B replan stopped')
            command = None if self.b_cancel_sent else {'kind': 'cancel'}
            self.b_cancel_sent = True
            return dict(pose=self.b_hold.copy(), phase='replan_cancel', gripper=command,
                        selected=None, confidence=None, locked=None, capture_state=None, error=None, event=None)
        if self.stage == 'grasp':
            result = super().compute_target(state, snapshot, feedback, period)
            if result['phase'] == 'grasp_complete' and self.args.live and 'insert' in self.plan_stages:
                self._request_insertion(snapshot)
                result.update(phase='insertion_prepare', pose=self.insertion_hold.copy(), gripper=None)
            return result
        just_activated = False
        if self.stage == 'insertion_prepare':
            self._prepare_insertion(snapshot)
            just_activated = self.stage == 'carry'
        if self.stage == 'carry':
            kwargs = {}
            sample = self.full_sample
            if sample['frame']['frame_id'] != self.last_target_frame:
                captured = sample['frame']['captured_at']
                paired = min(self.pose_history, key=lambda item: abs(item[0]-captured))
                kwargs = dict(ids=self.tracking_ids, points=sample['raw_points'], paired_pose=paired[1],
                              frame_metadata=dict(sample['frame'], masks=sample['masks'],
                                  control_time_s=time.monotonic(), paired_robot_received_at=paired[0]))
                self.last_target_frame = sample['frame']['frame_id']
            stick = state['stick'] if state['enabled'] and not just_activated else [0., 0.]
            result = self.insertion.step(stick, period, snapshot['pose'], **kwargs)
            core = self.insertion.core
            evidence_key = (result['phase'], result.get('controller_status'),
                            result.get('controller_result'), result.get('guidance_source'),
                            getattr(core, 'hold_reason', None))
            if evidence_key != self.last_insertion_evidence_key:
                self.log('insertion_control_state', phase=result['phase'],
                         status=result.get('controller_status'), result=result.get('controller_result'),
                         guidance_source=result.get('guidance_source'),
                         reason=getattr(core, 'hold_reason', None),
                         frame_id=sample['frame']['frame_id'],
                         confidence=result.get('confidence'), selected=result.get('selected'),
                         physical_grasp_validated=False, physical_insertion_validated=False)
                self.last_insertion_evidence_key = evidence_key
            self.controller.phase = result['phase']
            self.insertion_message = result.get('warning') or 'Steer to cup; release stick to hold; B recomputes grasps'
            return dict(result, error=None, event=None, capture_state=None, locked=None)
        return dict(pose=self.insertion_hold.copy(), phase=self.stage, gripper=None, selected=None,
                    confidence=None, locked=None, capture_state=None, error=None, event=None)

    def display_state(self, state=None):
        value = super().display_state(state)
        markers = []
        if self.full_sample is not None and self.roles is not None:
            points = dict(zip(self.tracking_ids, self.full_sample['raw_points']))
            labels = {}
            for role, key in self.roles['tube'].items():
                if role.endswith('_keypoint_id') and key is not None:
                    labels.setdefault(key, []).append('tube ' + role.removesuffix('_keypoint_id'))
            for cup in self.roles['cups']:
                for key in cup['opening_keypoint_ids']:
                    labels.setdefault(key, []).append(cup['object_name'] + ' rim')
                if cup.get('floor_keypoint_id') is not None:
                    labels.setdefault(cup['floor_keypoint_id'], []).append(cup['object_name'] + ' floor')
            for key in self.tracking_ids:
                markers.append((f"K{key} {'/'.join(labels.get(key, []))}", points[key]))
        value['markers'] = markers
        if self.stage == 'grasp':
            if self.result.get('phase') == 'grasp_complete':
                value['status'] = ('Grasp action finished; next VLM stage: insert' if 'insert' in self.plan_stages
                                   else 'VLM pick stage complete; human judges grasp; B recomputes grasps')
            value['controls'] = 'Stick move | A grasp | B refresh grasps | Q/Esc exit'
        else:
            value.update(grasps=(), ids=(), points=np.empty((0, 3)), confidence=None,
                         selected=None, locked=None, phase=self.result.get('phase', self.stage),
                         status=self.result.get('warning') or self.insertion_message,
                         controls='Stick: carry/insert/withdraw | B: recompute grasps | Q/Esc exit')
            if self.insertion is not None:
                value.update(ids=[cup['object_name'] for cup in self.roles['cups']],
                             points=self.insertion.mouths, confidence=self.insertion.beliefs,
                             selected=self.insertion.selected)
                if self.insertion.core.tip_command is not None:
                    value['markers'] += [('tip target', self.insertion.core.tip_command)]
        return value
