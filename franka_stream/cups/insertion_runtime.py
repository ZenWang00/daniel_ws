"""Connect the existing grasp entry to the existing held-object insertion control."""
from collections import deque
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .run import Experiment, frame_payload, observation, usable_observation
from .input import InputGate
from .ipc import atomic_json
from .insertion import (POINTS, InsertionControl, build_scene, check_openings, object_points, seat_in_pads,
                        transit_margin)
from .insertion_semantic import TASK, select_insertion_roles
from .kinematics import matrix
from .pour_reach import pour_margin
from .silhouette import OpeningTrack

# Before planning grasps, wait this long for a clear view of the tubes and every cup.
SHAPE_WAIT_S = 20.
TUBE_VIEWS = 5
# A tube that moved further than this while others were tried needs a new grasp.
GRASP_STALE_M = .02
# While the arm approaches it may hide a tube end; then the tube looks shorter.
TUBE_LENGTH_TOLERANCE_M = .01
PAIRED_POSE_AGE_S = .05
OPEN_WIDTH_M = .08
# A vessel must be held by its handle: grasps further from the chosen point are not used.
HANDLE_REACH_M = .04


class InsertionExperiment(Experiment):
    """Connect the grasp and insertion controls using measured tube and cup shapes.

    The stick chooses among all tubes that fit the task, as it does among cups,
    so steering starts only when every tube has a grasp.
    Insertion continues with the tube that the hand closed on.
    """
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
        self.cup_tracks = {}
        self.tubes = {}
        self.tube_views = {}
        self.held = None
        self.release = None  # 'opening', then 'done', after A in the insert stage.
        self.found = {}
        self.turn = 0
        self.shapes = None
        self.last_target_frame = None
        self.handoff_count = 0
        self.last_insertion_phase = None
        speed = getattr(args, 'insertion_speed', None)
        self.insertion_speed = self.stick_speed if speed is None else float(speed)
        if not np.isfinite(self.insertion_speed) or not 0 < self.insertion_speed <= .14:
            raise ValueError('Insertion cursor speed must be in (0, .14] m/s')

    @property
    def acting(self):
        """Whether the plan goes on after the grasp, with an insertion or by pouring."""
        return len(self.plan_stages) > 1

    def grasp_rules(self, sample, snapshot):
        if 'pour' not in self.plan_stages:
            return super().grasp_rules(sample, snapshot)
        vessel, = (dict(self.tubes[name]) for name in sample.get('names', self.names))
        mouths = np.array([track.value['center'] for track in self.cup_tracks.values()])
        height = mouths[:, 2].max()+transit_margin(vessel, True)

        def rate(hand_pose, joints):
            # The half turn of the hand decides whether joint 7 survives the tilt.
            # Franka's Cartesian interface keeps joint 3 where the arm has it now.
            joints = np.r_[joints[:2], snapshot['q'][2], joints[3:]]
            return pour_margin(joints, hand_pose, snapshot['F_T_EE'], vessel['tip'], vessel['ahead'], height, mouths,
                               self.bounds_min, self.bounds_max)
        return rate, dict(max_distance_m=HANDLE_REACH_M)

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
        if self.plan_stages not in (['pick'], ['pick', 'insert'], ['pick', 'pour']):
            raise ValueError('Unsupported compiled VLM stage sequence')
        atomic_json(self.directory/'compiled-plan.json', dict(task=self.task, stages=self.plan_stages,
                    plan=self.roles['plan'], tubes=self.roles['tubes'], cups=self.roles['cups'],
                    source='VLM_validated_plan', baseline='master-thesis-workspace@7f1d398'))
        self.announce('VLM plan: ' + ' -> '.join(self.plan_stages), event='plan_accepted',
                      stages=self.plan_stages, tubes=self.roles['tubes'], cups=self.roles['cups'])
        self.tracking_ids = self.roles['ids']
        return [dict(keypoint_index=tube['grasp_keypoint_id'], mask_id=tube['mask_id'],
                     weight=tube['weight'], object_name=tube['object_name']) for tube in self.roles['tubes']]

    def tracking_selection(self, selected):
        return self.roles['ids'], self.roles['mask_ids']

    def measured_shapes(self):
        if not self.acting:
            return None

        def axis_ids(tube):
            pairs = [(tube['tip_keypoint_id'], tube['top_keypoint_id']),
                     (tube['axis_toward_tip_keypoint_id'], tube['axis_from_keypoint_id'])]
            return [list(pair) for pair in pairs if None not in pair]

        def keypoints(tube):
            if 'back_keypoint_id' in tube:
                return dict(vessel_ids=[tube['tip_keypoint_id'], tube['back_keypoint_id'], tube['grasp_keypoint_id']])
            return dict(axis_ids=axis_ids(tube))

        return dict(tubes=[dict(mask_id=tube['mask_id'], **keypoints(tube)) for tube in self.roles['tubes']],
                    cup_mask_ids=[cup['mask_id'] for cup in self.roles['cups']])

    def bind_observation(self, frame, response):
        self.full_sample = observation(frame, response, self.tracking_ids)
        if self.acting:
            self._remember_shapes(frame, response['payload']['shapes'])
        indexes = [self.tracking_ids.index(key) for key in self.ids]
        # Only the tubes go to GraspNet. Their context cloud still includes neighbours.
        return dict(frame=frame, points=self.full_sample['points'][indexes],
                    masks=self.full_sample['masks'][indexes])

    def grasp_sample(self, sample):
        """The next tube in turn, alone: GraspNet spreads its samples over all targets it is given."""
        waiting = [index for index, name in enumerate(self.names) if name not in self.found]
        start = self.turn % max(1, len(waiting))
        for index in waiting[start:]+waiting[:start]:
            one = dict(sample, points=sample['points'][[index]], masks=sample['masks'][[index]],
                       ids=[self.ids[index]], names=[self.names[index]])
            if usable_observation(one):
                return one
        return None

    def finish_generation(self, sample, grasps, error=None, stage='selection'):
        """Keep this tube's grasp and go on with the others until every tube has one."""
        name = sample['names'][0]
        if error is not None:
            self.turn += 1
            self.schedule_grasp_retry(sample, error, stage)
            return False
        self.found[name] = grasps[0]
        for other, point in zip(self.names, self.sample['points']):
            if other in self.found and np.linalg.norm(point-self.found[other]['keypoint_world']) > GRASP_STALE_M:
                del self.found[other]
        waiting = [other for other in self.names if other not in self.found]
        if waiting:
            self.announce(f"Grasp found for {', '.join(self.found) or 'none'}; still looking for {', '.join(waiting)}",
                          event='tube_grasp_found', tube=name, waiting=waiting)
            return False
        self.install_grasps(sample, [self.found[other] for other in self.names])
        return True

    def check(self, frame):
        super().check(frame)
        self.announce('Insertion --check validates devices/models only; semantic roles, '
                      'grasp-to-insertion handoff and physical insertion are not tested.')

    def _remember_shapes(self, frame, shapes):
        """Keep the cups' openings, and the free tubes' axes until the hand closes."""
        self.shapes = shapes
        for cup in self.roles['cups']:
            name, opening = cup['object_name'], shapes['cups'][str(cup['mask_id'])]
            track = self.cup_tracks.setdefault(name, OpeningTrack())
            if 'error' not in opening and track.add(dict(opening, center=np.array(opening['center']))):
                self.log('cup_opening_accepted', cup=name, frame_id=frame['frame_id'],
                         opening={key: np.asarray(value).tolist() for key, value in track.value.items()})
        if self.stage != 'grasp':
            return
        reference = dict(frame_id=frame['frame_id'], captured_at=frame['captured_at'], source='rgbd')
        for role in self.roles['tubes']:
            name, seen = role['object_name'], shapes['tubes'][str(role['mask_id'])]
            if 'error' in seen:
                continue
            tube, views = self.tubes.get(name), self.tube_views.setdefault(name, [])
            if tube is None:
                views.append(seen)
                if len(views) == TUBE_VIEWS:
                    self.tubes[name] = dict(reference, **{
                        key: np.median([view[key] for view in views], axis=0).tolist() for key in seen})
            elif (frame['captured_at'] > tube['captured_at']
                    and abs(seen['length_m']-tube['length_m']) <= TUBE_LENGTH_TOLERANCE_M):
                tube.update(reference, **{key: seen[key] for key in (*POINTS, 'grip') if key in seen})
                tube.pop('ends_in_ee_m', None)

    def _missing_shapes(self):
        """Why insertion cannot be planned yet; empty when everything is measured."""
        return [f"{tube['object_name']}: {self.shapes['tubes'][str(tube['mask_id'])].get('error', 'measuring')}"
                for tube in self.roles['tubes'] if tube['object_name'] not in self.tubes]+[
            f"{cup['object_name']}: {self.shapes['cups'][str(cup['mask_id'])].get('error', 'measuring')}"
            for cup in self.roles['cups'] if self.cup_tracks[cup['object_name']].value is None]

    def plan_initial_grasps(self):
        if self.acting:
            deadline = time.monotonic()+SHAPE_WAIT_S
            while missing := self._missing_shapes():
                if time.monotonic() > deadline:
                    raise RuntimeError('Cannot measure the scene for insertion; '+'; '.join(missing))
                previous = self.full_sample['frame']['frame_id']
                frame = self.wait(lambda: (f if (f := self.camera.latest()) is not None
                                           and f['frame_id'] > previous else None), 'Waiting for next RGB-D')
                tracked = self.exchange(self.vision, 'track', frame_payload(frame), frame['arrays'],
                                        'Measuring tubes and cups; keep the view clear')
                self.sample = self.bind_observation(frame, tracked)
            openings = {name: track.value for name, track in self.cup_tracks.items()}
            for name, tube in self.tubes.items():
                try:
                    check_openings(openings, tube)
                except ValueError as error:
                    raise ValueError(f'{name} into {error}') from error
            atomic_json(self.directory/'initial-insertion-geometry.json', dict(
                tubes=self.tubes, cups={name: {key: np.asarray(value).tolist() for key, value in opening.items()}
                                        for name, opening in openings.items()}))
        super().plan_initial_grasps()

    def _accept_b_replan(self, snapshot, feedback):
        previous_stage = self.stage
        self.controller.phase = 'capture_stopped'
        self.controller.hold_pose = np.asarray(snapshot['pose']).copy()
        if getattr(self.controller, 'core', None) is not None:
            self.controller.core.cancel_capture()
        accepted = super().request_replan(snapshot, feedback)
        if accepted:
            self.found, self.turn = {}, 0
            if self.release == 'done':
                self._leave_released_tube()
            elif self.insertion is not None and previous_stage == 'carry':
                self._remember_held_tube(snapshot)
            self.stage = 'grasp'
            self.insertion = self.release = None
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
        if self.release == 'opening':
            self.announce('B ignored: wait until the gripper is open.', event='replan_ignored', phase='opening')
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

    def _remember_held_tube(self, snapshot):
        # B holds the wrist and sends no open command. Until the tube is seen
        # whole again, it is where the hand holds it, not at the pickup site.
        ends = self.insertion.held_endpoints(snapshot['pose'])
        self.tubes[self.held].update(
            zip(POINTS, ends.tolist()), captured_at=self.replan_requested_at,
            source='held_fk_at_replan', ends_in_ee_m=self.insertion.local_ends.tolist())

    def _open_gripper(self, snapshot):
        """The operator's A in the insert stage lets go of the tube; nothing opens by itself."""
        self.release = 'opening'
        ends = self.insertion.held_endpoints(snapshot['pose'])
        self.tubes[self.held].update(zip(POINTS, ends.tolist()), captured_at=time.monotonic(),
                                     source='released_by_operator')
        self.tubes[self.held].pop('ends_in_ee_m', None)
        self.announce(f'A: opening the gripper to release {self.held}.', event='release_requested', tube=self.held,
                      cup=self.roles['cups'][self.insertion.selected]['object_name'], ends_m=ends,
                      insertion_depth_reached=self.insertion.core.alpha)
        return dict(kind='open', width=OPEN_WIDTH_M)

    def _check_opening(self, feedback):
        status, error = feedback.get('status'), feedback.get('error')
        if status == 'pending':
            return
        if status not in ('succeeded', 'failed', 'cancelled', 'rejected'):
            raise RuntimeError(f'Gripper opening unconfirmed: {error or status}')
        self.release = 'done' if status == 'succeeded' else None
        self.announce(f'{self.held} released; steer away to raise the open hand.' if self.release else
                      f'Gripper did not open ({error or status}); press A to try again.',
                      event='release_finished', tube=self.held, status=status, error=error)

    def _leave_released_tube(self):
        """B goes on with the other tubes; the last one can be grasped again."""
        kept = [index for index, name in enumerate(self.names) if name != self.held]
        if not kept:
            return
        self.ids, self.names = [self.ids[index] for index in kept], [self.names[index] for index in kept]
        weights = np.array(self.weights)[kept]
        self.weights = (weights/weights.sum()).tolist()
        self.sample = dict(self.sample, points=self.sample['points'][kept], masks=self.sample['masks'][kept])

    def _start_insertion(self, snapshot, stamp, selected):
        self.insertion_requested_at = time.monotonic()
        self.held = self.names[self.ids.index(self.grasps[selected]['keypoint_index'])]
        self.announce(f'Gripper action finished; binding {self.held} to the measured wrist.',
                      event='insertion_handoff_started', held=self.held,
                      grasp_verification='operator_judges_no_automatic_empty_check',
                      robot_gripper_command_sent=False)
        tool = self.grasps[0]['validation']  # The same hand geometry for every grasp.
        hand = matrix(snapshot['pose']) @ np.linalg.inv(matrix(tool['F_T_EE'])) @ matrix(tool['F_T_TCP'])
        pads, jaw = hand[:3, 3], hand[:3, 1]
        tube, seating = dict(self.tubes[self.held]), None
        if 'ends_in_ee_m' in tube:
            wrist = np.asarray(snapshot['pose'])
            tube.update(zip(POINTS, wrist[:3]+Rotation.from_quat(wrist[3:]).apply(tube['ends_in_ee_m'])))
        else:
            # The tube is stationary until the hand closes. Closing then turns it
            # flat against the pads, so its direction comes from the measured
            # closed hand, not from the last image before it.
            before = object_points(tube)
            axis = (before[1]-before[0])/np.linalg.norm(before[1]-before[0])
            # The pads hold a tube on its own axis, but a vessel at its handle.
            held_at = np.array(tube['grip']) if 'grip' in tube else before[0]
            tube.update(zip(POINTS, seat_in_pads(before, held_at, held_at+axis, pads, jaw)))
            seating = dict(ends_before_closing_m=before.tolist(), measured=False,
                           turned_by_closing_deg=float(np.degrees(np.arcsin(min(1., abs(axis @ jaw))))),
                           source='flat_parallel_pads_at_measured_closure_pose')
        scene = build_scene(self.roles['cups'], {name: track.value for name, track in self.cup_tracks.items()},
                            tube, snapshot['pose'], self.full_sample['frame']['arrays']['T_base_camera'][:3, 0],
                            pads, jaw)
        self.handoff_count += 1
        scene.update(held=self.held, tube_seating=seating, closed_at=self.insertion_requested_at,
                     robot_received_at=stamp, insertion_speed_m_s=self.insertion_speed,
                     tube_reference={key: tube[key] for key in ('frame_id', 'captured_at', 'source')},
                     physical_grasp_validated=False)
        self.insertion = InsertionControl(scene, self.bounds_min, self.bounds_max, self.insertion_speed)
        atomic_json(self.directory/f'insertion-handoff-{self.handoff_count}.json', scene)
        self.log('insertion_geometry_ready', handoff=self.handoff_count, robot_received_at=stamp,
                 cup_count=len(scene['cups']), tube_reference=scene['tube_reference'], tube_seating=seating,
                 robot_gripper_command_sent=False)
        self.stage = 'carry'
        self.controller.phase = self.insertion.phase
        self.last_target_frame = self.full_sample['frame']['frame_id']
        self.last_insertion_phase = None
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
            if result['phase'] == 'grasp_complete' and self.args.live and self.acting:
                self._start_insertion(snapshot, stamp, result['selected'])
                result.update(phase=self.controller.phase, pose=np.asarray(snapshot['pose']).copy(), gripper=None)
            return result
        self._use_new_view()
        if self.release == 'opening':
            self._check_opening(feedback or {'status': 'pending'})
        stick = state['stick'] if state['enabled'] and self.release != 'opening' else [0., 0.]
        result = self.insertion.step(
            stick, period, snapshot['pose'], joints=snapshot['q'], flange_to_ee=snapshot['F_T_EE'],
            openings=[self.cup_tracks[cup['object_name']].value for cup in self.roles['cups']])
        if result['phase'] != self.last_insertion_phase:
            self.log('insertion_control_state', phase=result['phase'], reason=result['warning'],
                     frame_id=self.full_sample['frame']['frame_id'],
                     confidence=result['confidence'], selected=result['selected'],
                     physical_grasp_validated=False, physical_insertion_validated=False)
            self.last_insertion_phase = result['phase']
        if result['ready_finished']:
            # A stick held during the automatic motion must be centered first.
            self.pad.gate = InputGate()
            self.log('carry_ready', pose=result['pose'], tube_views=len(self.insertion.views),
                     tube_ends_in_ee_m=self.insertion.local_ends.tolist(), physical_grasp_validated=False)
        if state['a_pressed'] and self.release is None and result['phase'] in ('insert', 'pour'):
            result['gripper'] = self._open_gripper(snapshot)
        if self.release == 'opening':
            result['warning'] = 'Opening the gripper; holding'
        elif self.release == 'done':
            result['warning'] = f'{self.held} released; steer away to raise the open hand; B continues'
        elif result['phase'] in ('insert', 'pour'):
            result['warning'] += '; A opens the gripper'
        self.controller.phase = result['phase']
        self.insertion_message = result['warning']
        return dict(result, error=None, event=None, capture_state=None, locked=None)

    def _use_new_view(self):
        """Pass the newest view of the held tube on once, with the wrist pose of its capture time."""
        frame = self.full_sample['frame']
        if frame['frame_id'] <= self.last_target_frame or frame['captured_at'] <= self.insertion_requested_at:
            return
        self.last_target_frame = frame['frame_id']
        stamp, wrist = min(self.pose_history, key=lambda item: abs(item[0]-frame['captured_at']))
        mask = next(tube['mask_id'] for tube in self.roles['tubes'] if tube['object_name'] == self.held)
        tube = self.shapes['tubes'][str(mask)]
        used = ('error' not in tube and abs(stamp-frame['captured_at']) <= PAIRED_POSE_AGE_S
                and self.insertion.see_tube(tube, wrist))
        self.log('insertion_observation', frame_id=frame['frame_id'],
                 age_s=time.monotonic()-frame['captured_at'], paired_robot_received_at=stamp,
                 paired_pose=wrist.tolist(), held=self.held, tube=tube, tube_used=used, cups=self.shapes['cups'],
                 accepted_openings={name: track.value['center'].tolist() for name, track in self.cup_tracks.items()})

    def display_state(self, state=None):
        value = super().display_state(state)
        # The measured shapes, so that a wrong one is visible before moving.
        outlines, markers = [], []
        for name, track in self.cup_tracks.items():
            if track.value is not None:
                angle = np.linspace(0., 2.*np.pi, 25)
                outlines.append(track.value['center']+track.value['radius_m']*np.column_stack(
                    (np.cos(angle), np.sin(angle), np.zeros(25))))
                markers.append((name+' opening', track.value['center']))
        tubes = {name: object_points(tube) for name, tube in self.tubes.items()}
        if self.insertion is not None:
            tubes = {self.held: (tubes[self.held] if self.release else
                                 self.insertion.held_endpoints(self.pose_history[-1][1]))}
        for name, ends in tubes.items():
            outlines.append([ends[1], ends[0], *ends[2:]])
            markers += ([(name+' spout', ends[0])] if len(ends) == 3 else
                        [(name+' tip', ends[0]), (name+' top', ends[1])])
        value.update(markers=markers, outlines=outlines)
        if self.stage == 'grasp':
            if self.result.get('phase') == 'grasp_complete':
                value['status'] = (f'Grasp action finished; next VLM stage: {self.plan_stages[1]}' if self.acting
                                   else 'VLM pick stage complete; human judges grasp; B recomputes grasps')
            value['controls'] = 'Stick move | A grasp | B refresh grasps | Q/Esc exit'
        else:
            value.update(grasps=(), ids=(), points=np.empty((0, 3)), confidence=None,
                         selected=None, locked=None, phase=self.result.get('phase', self.stage),
                         status=self.result.get('warning') or self.insertion_message,
                         controls='Stick: carry/insert or pour/withdraw | A in insert or pour: open gripper | '
                                  'B: recompute grasps | Q/Esc exit')
            if self.insertion is not None:
                value.update(ids=[cup['object_name'] for cup in self.roles['cups']],
                             points=self.insertion.mouths, confidence=self.insertion.beliefs,
                             selected=self.insertion.selected)
                if self.insertion.tip_command is not None:
                    value['markers'] += [('tip target', self.insertion.tip_command)]
        return value
