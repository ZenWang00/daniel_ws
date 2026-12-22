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
from .insertion import build_scene, InsertionControl, locate_rim, seat_in_pads
from .insertion_semantic import TASK, select_insertion_roles
from .kinematics import matrix


class InsertionExperiment(Experiment):
    """Connect the grasp and insertion controls using identified RGB-D landmarks."""
    cups_fixed_per_attempt = False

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
        self.insertion_message = ''
        self.pose_history = deque(maxlen=500)
        self.pregrasp_points = None
        self.tube_end_ids = []
        self.tube_reference = None
        self.cup_references = {}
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
        # Same sampler; more candidates for functional object landmarks.
        return dict(super().vision_config(), num_candidates_per_mask=24,
                    min_dist_bt_keypoints=.008, visual_tracking=True,
                    validate_multi_site_geometry=False)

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
        sample = observation(frame, response, self.tracking_ids)
        raw = np.asarray(response['arrays']['raw_points'])
        if raw.shape != sample['points'].shape:
            raise ValueError('Insertion raw keypoints do not match tracked identities')
        sample['raw_points'] = raw.copy()
        self.full_sample = sample
        if self.pregrasp_points is not None and self.stage == 'grasp':
            self._remember_pregrasp_points(sample)
        indexes = [self.tracking_ids.index(key) for key in self.ids]
        # Only the tube goes to GraspNet. Its context cloud still includes neighbours.
        return dict(frame=frame, points=self.full_sample['points'][indexes],
                    masks=self.full_sample['masks'][indexes])

    def check(self, frame):
        super().check(frame)
        self.announce('Insertion --check validates devices/models only; semantic roles, '
                      'grasp-to-insertion handoff and physical insertion are not tested.')

    def _remember_pregrasp_points(self, sample):
        frame = sample['frame']
        reference = dict(frame_id=frame['frame_id'], captured_at=frame['captured_at'], source='rgbd')
        raw = sample['raw_points']
        end_rows = [self.tracking_ids.index(key) for key in self.tube_end_ids]
        last = self.tube_reference
        if ((last is None or frame['captured_at'] > last.get('estimated_at', last['captured_at']))
                and np.isfinite(raw[end_rows]).all()
                and np.linalg.norm(raw[end_rows[1]] - raw[end_rows[0]]) > 1e-9):
            tube_rows = [self.tracking_ids.index(key) for role, key in self.roles['tube'].items()
                         if role.endswith('_keypoint_id') and key is not None]
            self.pregrasp_points[tube_rows] = raw[tube_rows]
            self.tube_reference = reference.copy()
        for cup in self.roles['cups']:
            name = cup['object_name']
            last = self.cup_references.get(name)
            if last is not None and frame['captured_at'] <= last['captured_at']:
                continue
            mouth_rows = [self.tracking_ids.index(key) for key in cup['mouth_keypoint_ids']]
            floor_rows = [self.tracking_ids.index(key) for key in cup['floor_keypoint_ids']]
            current = raw[mouth_rows]
            layout = self.pregrasp_points[mouth_rows] if last is not None else None
            if layout is not None and not np.isfinite(layout).all():
                layout = None
            located = locate_rim(cup['mouth_keypoint_ids'], current, layout, last, reference,
                                 self.geometry.get('keypoint_sigma_m', .002))
            if located is None:
                continue
            mouth, mouth_reference, visible = located
            cache = self.geometry['observed_floor_cache']
            if visible.all() and np.isfinite(raw[floor_rows]).all():
                cache[name] = dict(xyz=raw[floor_rows].mean(axis=0).tolist(), rim=mouth.tolist(),
                                   rim_layout=current.tolist(), rim_keypoint_ids=list(cup['mouth_keypoint_ids']),
                                   frame=frame['frame_id'],
                                   captured_at=frame['captured_at'], source_keypoint_ids=cup['floor_keypoint_ids'],
                                   semantic_role_verified=False)
            elif name in cache:
                prior = cache[name]
                floor_layout = prior.get('rim_layout')
                moved = (floor_layout is not None and np.any(np.linalg.norm(
                    current[visible] - np.asarray(floor_layout)[visible], axis=1) > .005))
                if moved or np.linalg.norm(mouth - prior['rim']) > .005:
                    del cache[name]
                    floor_only_rows = sorted(set(floor_rows) - set(mouth_rows))
                    self.pregrasp_points[floor_only_rows] = np.nan
            if visible.all():
                self.pregrasp_points[mouth_rows] = current
            self.cup_references[name] = dict(mouth_reference, center=mouth.tolist())

    def plan_initial_grasps(self):
        if 'insert' not in self.plan_stages:
            return super().plan_initial_grasps()
        self.geometry = dict(self.geometry_overrides)
        self.geometry.pop('observed_floor_cache', None)
        # Bind the model's functional references. No tube-size estimation or
        # circular/level opening certification is required before GraspNet.
        scene = build_scene(self.roles, self.tracking_ids, self.full_sample['raw_points'],
                            self.robot.snapshot()['pose'],
                            self.full_sample['frame']['arrays']['T_base_camera'][:3, 0], self.geometry)
        # Keep world coordinates, not the object-to-wrist transform measured while
        # the wrist is still in its approach pose.
        self.tube_reference = None
        self.cup_references = {}
        self.tube_end_ids = [scene['tube_landmark_bindings'][end]['keypoint_id'] for end in ('tip', 'top')]
        self.pregrasp_points = self.full_sample['raw_points'].copy()
        self.geometry['observed_floor_cache'] = {}
        self._remember_pregrasp_points(self.full_sample)
        atomic_json(self.directory/'initial-insertion-geometry.json', dict(
            frame_id=self.full_sample['frame']['frame_id'], geometry=self.geometry,
            landmark_bindings=scene.get('landmark_bindings'),
            source='functional_keypoint_estimate', semantic_role_verified=False,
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
            if self.insertion is not None and previous_stage == 'carry':
                self._remember_held_geometry(snapshot)
            self.stage = 'grasp'
            self.insertion = None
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

    def _remember_held_geometry(self, snapshot):
        # B holds the wrist and sends no open command. Until the next observation,
        # the carried tube is at its last estimated attachment, not the pickup site.
        control = self.insertion
        ends = control.held_endpoints(snapshot['pose'])
        for role, key in self.roles['tube'].items():
            if role.endswith('_keypoint_id') and key is not None:
                self.pregrasp_points[self.tracking_ids.index(key)] = np.nan
        for key, xyz in zip(self.tube_end_ids, ends):
            self.pregrasp_points[self.tracking_ids.index(key)] = xyz
        self.tube_reference = dict(max(control.end_references, key=lambda item: item['frame_id']),
                                   source='held_fk_at_replan', estimated_at=self.replan_requested_at,
                                   ends_in_ee_m=Rotation.from_quat(snapshot['pose'][3:]).inv().apply(
                                       ends - snapshot['pose'][:3]).tolist(),
                                   endpoint_references=[dict(item) for item in control.end_references])
        for i, cup in enumerate(self.roles['cups']):
            name = cup['object_name']
            layout = control.mouth_layouts[i]
            if layout is not None:
                rows = [self.tracking_ids.index(key) for key in cup['mouth_keypoint_ids']]
                self.pregrasp_points[rows] = layout
            self.cup_references[name] = dict(control.mouth_references[i], center=control.mouths[i].tolist())
            floor = control.static_floors.get(name)
            if floor is None:
                self.geometry['observed_floor_cache'].pop(name, None)
                for key in set(cup['floor_keypoint_ids']) - set(cup['mouth_keypoint_ids']):
                    self.pregrasp_points[self.tracking_ids.index(key)] = np.nan
            else:
                self.geometry['observed_floor_cache'][name] = dict(
                    xyz=np.asarray(floor['xyz']).tolist(), rim=np.asarray(floor['rim']).tolist(),
                    frame=floor['frame'], captured_at=floor['captured_at'],
                    source_keypoint_ids=cup['floor_keypoint_ids'], semantic_role_verified=False)
                if floor.get('rim_layout') is not None:
                    self.geometry['observed_floor_cache'][name]['rim_layout'] = floor['rim_layout'].tolist()
                    self.geometry['observed_floor_cache'][name]['rim_keypoint_ids'] = list(cup['mouth_keypoint_ids'])

    def _start_insertion(self, snapshot, stamp):
        self.insertion_requested_at = time.monotonic()
        self.announce('Gripper action finished; binding the held tube to the measured wrist.',
                      event='insertion_handoff_started',
                      grasp_verification='operator_judges_no_automatic_empty_check',
                      robot_gripper_command_sent=False)
        # The tube is stationary until the hand closes. Closing then turns it flat
        # against the pads, so its direction comes from the measured closed hand,
        # not from the last image before it. Endpoints seen later replace this.
        points = self.pregrasp_points.copy()
        seating = None
        if self.tube_reference['source'] == 'held_fk_at_replan':
            wrist = np.asarray(snapshot['pose'])
            ends = wrist[:3] + Rotation.from_quat(wrist[3:]).apply(self.tube_reference['ends_in_ee_m'])
            for key, xyz in zip(self.tube_end_ids, ends):
                points[self.tracking_ids.index(key)] = xyz
        else:
            tool = self.grasps[0]['validation']  # The same hand geometry for every grasp.
            hand = matrix(snapshot['pose']) @ np.linalg.inv(matrix(tool['F_T_EE'])) @ matrix(tool['F_T_TCP'])
            rows = [self.tracking_ids.index(key) for role, key in self.roles['tube'].items()
                    if role.endswith('_keypoint_id') and key is not None]
            end_rows = [self.tracking_ids.index(key) for key in self.tube_end_ids]
            tip, top = before = points[end_rows]
            points[rows] = seat_in_pads(points[rows], tip, top, hand[:3, 3], hand[:3, 1])
            seating = dict(ends_before_closing_m=before.tolist(), turned_by_closing_deg=float(np.degrees(
                np.arcsin(min(1., abs((top-tip) @ hand[:3, 1])/np.linalg.norm(top-tip))))),
                source='flat_parallel_pads_at_measured_closure_pose', measured=False)
        scene = build_scene(self.roles, self.tracking_ids, points,
                            snapshot['pose'], self.full_sample['frame']['arrays']['T_base_camera'][:3, 0],
                            self.geometry, handoff_cup_references=self.cup_references)
        newest = max([self.tube_reference, *self.cup_references.values()],
                     key=lambda item: item['frame_id'])
        self.handoff_count += 1
        source = ('held_fk_with_measured_closure_pose' if self.tube_reference['source'] == 'held_fk_at_replan'
                  else 'pregrasp_rgbd_with_measured_closure_pose')
        scene.update(frame_id=newest['frame_id'], captured_at=newest['captured_at'],
                     paired_robot_received_at=stamp, confirmed_at=self.insertion_requested_at,
                     insertion_speed_m_s=self.insertion_speed,
                     tube_reference=self.tube_reference, cup_references=self.cup_references.copy(),
                     handoff_anchor_source=source, tube_seating=seating,
                     handoff_trigger='gripper_action_finished_no_grasp_classification',
                     physical_grasp_validated=False)
        self.insertion = InsertionControl(scene, self.bounds_min, self.bounds_max, self.insertion_speed,
                                          auto_ready=True)
        atomic_json(self.directory/f'insertion-handoff-{self.handoff_count}.json', scene)
        self.log('insertion_geometry_ready', frame_id=scene['frame_id'],
                 closure_robot_received_at=stamp, handoff=self.handoff_count,
                 cup_count=len(scene['cups']), source=scene['handoff_anchor_source'], tube_seating=seating,
                 robot_gripper_command_sent=False)
        self.stage = 'carry'
        self.controller.phase = self.insertion.core.phase
        self.last_target_frame = self.full_sample['frame']['frame_id']
        self.last_insertion_evidence_key = None
        self.pad.gate = InputGate()
        self.insertion_message = 'Automatic lift, then upright; stick is ignored until it finishes; B stops and recomputes grasps.'
        if seating is not None:
            self.insertion_message += f" Closing turned the tube by about {seating['turned_by_closing_deg']:.0f} deg."
        self.announce(self.insertion_message, event='insertion_started',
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
                self._start_insertion(snapshot, stamp)
                result.update(phase=self.controller.phase, pose=np.asarray(snapshot['pose']).copy(), gripper=None)
            return result
        kwargs = {}
        sample = self.full_sample
        now = time.monotonic()
        if ((self.last_target_frame is None or sample['frame']['frame_id'] > self.last_target_frame)
                and sample['frame']['captured_at'] > self.insertion_requested_at):
            captured = sample['frame']['captured_at']
            paired = min(self.pose_history, key=lambda item: abs(item[0]-captured))
            kwargs = dict(ids=self.tracking_ids, points=sample['raw_points'], paired_pose=paired[1],
                          frame_metadata=dict(sample['frame'], masks=sample['masks'],
                              control_time_s=now, paired_robot_received_at=paired[0]))
            self.last_target_frame = sample['frame']['frame_id']
        stick = state['stick'] if state['enabled'] else [0., 0.]
        result = self.insertion.step(stick, period, snapshot['pose'], now=now, joints=snapshot['q'],
                                     flange_to_ee=snapshot['F_T_EE'], **kwargs)
        if result.get('frame_consumed'):
            packet = result['observation']
            flower = packet['flowers']['tube_01']
            self.log('insertion_observation', frame_id=packet['frame_index'],
                     tracking_age_s=now-packet['frame_time_s'], fresh=packet['frame_valid'],
                     paired_robot_received_at=packet['paired_robot_received_at'],
                     tube={end: dict(source=flower[end]['source'], reference=flower[end]['reference'])
                           for end in ('tip', 'top')},
                     cups={name: dict(mouth=vase['rim']['source'], mouth_reference=vase['rim']['reference'],
                                      floor=vase['floor']['source'], floor_frame=vase['floor'].get('observed_frame'))
                           for name, vase in packet['vases'].items()})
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
        if result.get('ready_finished'):
            # A stick held during the automatic motion must be centered first.
            self.pad.gate = InputGate()
            self.log('carry_ready', pose=result['pose'], physical_grasp_validated=False)
        self.controller.phase = result['phase']
        self.insertion_message = result.get('warning') or 'Steer to cup; release stick to hold; B recomputes grasps'
        return dict(result, error=None, event=None, capture_state=None, locked=None)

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
                for role in ('mouth', 'floor'):
                    for key in cup[role + '_keypoint_ids']:
                        labels.setdefault(key, []).append(cup['object_name'] + ' ' + role + ' reference')
                    group = np.array([points[key] for key in cup[role + '_keypoint_ids']])
                    if np.isfinite(group).all():
                        markers.append((cup['object_name'] + ' ' + role + ' estimate', group.mean(axis=0)))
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
