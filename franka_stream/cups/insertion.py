"""Carry a held object and insert it into a cup or pour from it with the paper's rules.

After the hand closes, the wrist rises and turns the object upright by itself. The
stick then drives the paper's law (``insertion_law.py`` for a tube, ``pouring_law.py``
for a vessel). The object's place in the hand is recorded when it stands upright, as
in the paper's Eq. (3), and from then on measured wrist poses alone say where its tip
or spout is.

A tube is described by its two ends. A vessel is described by its spout, a point
straight above it and a point ahead of it in the pouring direction.
"""
from copy import deepcopy
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from .hand_turn import turn_step
from .insertion_law import FLOOR_GAP_M, InsertionLaw, opening_scales
from .pouring_law import PourLaw, pour_scales

DEFAULT_INSERTION_SPEED = .005
# Transit height: the upright tip above the highest opening (paper: z0 above obstacles).
TRANSIT_MARGIN_M = .05
# After the hand closes: raise vertically to transit height, then stand the tube up.
READY_LIFT_SPEED = .01
READY_TURN_SPEED = .3
# The command waits while the measured wrist trails it by more than this.
READY_LEAD_M, READY_LEAD_RAD = .008, .06
CARRY_LEAD_M, CARRY_LEAD_RAD = .012, .08
READY_POSITION_TOLERANCE_M, READY_ANGLE_TOLERANCE_RAD = .005, np.deg2rad(2.)
# A view of the held tube counts only if the whole tube is seen near where the
# closed pads must hold it. A hidden end makes it look shorter.
HELD_LENGTH_TOLERANCE_M, HELD_ANGLE_TOLERANCE_RAD = .015, np.deg2rad(15.)
HELD_VIEWS = 5
CONTROLLER = "ReKepLab/ReKep/tulip_control.py:TulipControl"
POUR_CONTROLLER = "ReKepLab/ReKep/pour_control.py:PourControl"
POINTS = ("tip", "top", "ahead")


def object_points(item):
    """Tip and top of a tube; spout, above and ahead of a vessel."""
    return np.array([item[key] for key in POINTS if key in item], dtype=float)


def _pose(value):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or abs(np.linalg.norm(pose[3:]) - 1.) > .01):
        raise ValueError("Insertion requires a finite measured EE xyz/xyzw pose")
    return pose.copy()


def seat_in_pads(points, tip, top, pads, jaw):
    """Move a tube observed before closing to where the closed flat pads hold it.

    Parallel pads turn a tube until it lies flat against both and center it
    between them. Only its direction along ``jaw`` is corrected; its turn within
    the pad plane and the held place along the tube stay as observed.
    ``pads`` is the point between the fingertips and ``jaw`` the closing axis.
    """
    points, tip, top = (np.asarray(value, dtype=float) for value in (points, tip, top))
    jaw = np.asarray(jaw, dtype=float)/np.linalg.norm(jaw)
    axis = (top-tip)/np.linalg.norm(top-tip)
    along = float(axis @ jaw)
    flat = axis-along*jaw
    size = np.linalg.norm(flat)
    if size < 1e-6:  # Held end-on: the pads do not define a direction.
        return points.copy()
    pivot = tip+((pads-tip) @ axis)*axis
    # Shortest turn from the observed axis onto the pad plane.
    turn = np.cross(axis, flat/size)
    if np.linalg.norm(turn) > 0.:
        turn *= np.arctan2(abs(along), size)/np.linalg.norm(turn)
    return pivot-((pivot-pads) @ jaw)*jaw+Rotation.from_rotvec(turn).apply(points-pivot)


def check_openings(openings, tube):
    """Raise if the paper's Table II and Eq. (7) have no solution for a cup."""
    transit = max(item['center'][2] for item in openings.values())+TRANSIT_MARGIN_M
    for name, item in openings.items():
        try:
            if 'ahead' in tube:
                pour_scales(item['radius_m'])
            else:
                opening_scales(item['radius_m'], tube['tip_radius_m'], transit, item['center'][2],
                               item['floor_z']+FLOOR_GAP_M)
        except ValueError as error:
            raise ValueError(f'{name}: {error}') from error


def build_scene(cups, openings, tube, measured_pose, camera_right, pads, jaw):
    """Everything insertion needs at closure, in plain numbers for the log.

    ``tube`` holds world ends at the closed hand, ``pads`` the point between the
    fingertips and ``jaw`` the closing axis.
    """
    pose = _pose(measured_pose)
    inverse = Rotation.from_quat(pose[3:]).inv()
    ends, pouring = object_points(tube), 'ahead' in tube
    if ends.shape != (2+pouring, 3) or not np.isfinite(ends).all() or np.linalg.norm(ends[1]-ends[0]) < .02:
        raise ValueError('Insertion needs both measured tube ends')
    if not cups:
        raise ValueError('At least one insertion target is required')
    return dict(
        controller=POUR_CONTROLLER if pouring else CONTROLLER, tcp_pose=pose.tolist(),
        camera_right_world=np.asarray(camera_right, dtype=float).tolist(),
        tube=dict(ends_in_ee_m=inverse.apply(ends-pose[:3]).tolist(),
                  **{key: float(tube[key]) for key in ('length_m', 'radius_m', 'tip_radius_m') if key in tube}),
        pads_in_ee_m=inverse.apply(np.asarray(pads)-pose[:3]).tolist(),
        jaw_in_ee=inverse.apply(np.asarray(jaw)).tolist(),
        cups=[dict(object_name=cup['object_name'], mask_id=cup['mask_id'], weight=float(cup['weight']),
                   opening={key: np.asarray(value).tolist() for key, value in openings[cup['object_name']].items()})
              for cup in cups],
        transit_margin_m=TRANSIT_MARGIN_M, floor_gap_m=FLOOR_GAP_M,
        grasp_verification='operator_observation', grasp_release_automatic=False)


def transit_margin(tube, pouring):
    """Height of the tip or spout above the highest rim while carrying."""
    return TRANSIT_MARGIN_M+(tube['length_m'] if pouring else 0.)


def _stand_up(rotation, local_ends):
    """Shortest world rotation that brings the tip-to-top axis to world up."""
    axis = rotation.apply(local_ends[1]-local_ends[0])
    axis /= np.linalg.norm(axis)
    turn = np.cross(axis, [0., 0., 1.])
    size = np.linalg.norm(turn)
    if size < 1e-9:
        return np.zeros(3) if axis[2] > 0. else np.array([np.pi, 0., 0.])
    return turn/size*np.arctan2(size, axis[2])


def _pose_error(measured, target):
    return (float(np.linalg.norm(measured[:3]-target[:3])),
            float((Rotation.from_quat(measured[3:])*Rotation.from_quat(target[3:]).inv()).magnitude()))


class InsertionControl:
    def __init__(self, scene, lower, upper, speed=DEFAULT_INSERTION_SPEED):
        if scene.get('controller') not in (CONTROLLER, POUR_CONTROLLER):
            raise ValueError('Insertion scene must identify the paper controller')
        if not np.isfinite(speed) or not 0. < speed <= .14:
            raise ValueError('Insertion cursor speed must be in (0, .14] m/s')
        self.scene = deepcopy(scene)
        self.pouring = scene['controller'] == POUR_CONTROLLER
        # A vessel hangs below its spout, so the spout passes that much higher over the rims.
        self.transit_margin = transit_margin(scene['tube'], self.pouring)
        self.lower, self.upper, self.speed = np.array(lower, dtype=float), np.array(upper, dtype=float), float(speed)
        self.openings = [cup['opening'] for cup in self.scene['cups']]
        self.local_ends = np.array(scene['tube']['ends_in_ee_m'], dtype=float)
        self.expected_ends = self.local_ends.copy()
        self.views = deque(maxlen=50)
        self.command = _pose(scene['tcp_pose'])
        self.ready_stage = 'lift'
        self.core = None

    @property
    def pose(self):
        return (self.command if self.core is None else self.core.pose).copy()

    @property
    def phase(self):
        return self.ready_stage or (('pour' if self.pouring else 'insert') if self.core.locked else 'transit')

    @property
    def mouths(self):
        return np.array([item['center'] for item in self.openings], dtype=float)

    @property
    def beliefs(self):
        weights = np.array([cup['weight'] for cup in self.scene['cups']])
        return weights/weights.sum() if self.core is None else self.core.beliefs.copy()

    @property
    def selected(self):
        return None if self.core is None else self.core.active

    @property
    def tip_command(self):
        return None if self.core is None else self.core.tip_command.copy()

    def held_endpoints(self, measured_pose):
        pose = _pose(measured_pose)
        return pose[:3]+Rotation.from_quat(pose[3:]).apply(self.local_ends)

    def see_tube(self, tube, wrist_pose):
        """Refine the tube's place in the hand from one view, until steering starts.

        ``wrist_pose`` is the measured pose at the image's capture time. Returns
        whether the view was used.
        """
        if self.ready_stage is None or self.pouring:
            return False
        wrist = _pose(wrist_pose)
        ends = Rotation.from_quat(wrist[3:]).inv().apply(np.array([tube['tip'], tube['top']])-wrist[:3])
        axis, expected = ends[1]-ends[0], self.expected_ends[1]-self.expected_ends[0]
        angle = np.arccos(np.clip(axis @ expected/np.linalg.norm(axis)/np.linalg.norm(expected), -1., 1.))
        if (abs(np.linalg.norm(axis)-self.scene['tube']['length_m']) > HELD_LENGTH_TOLERANCE_M
                or angle > HELD_ANGLE_TOLERANCE_RAD):
            return False
        # The flat pads leave no freedom along the closing axis.
        self.views.append(seat_in_pads(ends, *ends, self.scene['pads_in_ee_m'], self.scene['jaw_in_ee']))
        if len(self.views) >= HELD_VIEWS:
            self.local_ends = np.median(self.views, axis=0)
        return True

    def _get_ready(self, measured, dt):
        """Advance the automatic lift or turn; the wrist never moves sideways.

        The lift ends where the upright tip will sit at transit height, so the
        turn in place cannot swing the tip below it.
        """
        command = self.command
        rotation = Rotation.from_quat(command[3:])
        turn = _stand_up(rotation, self.local_ends)
        lag, lag_angle = _pose_error(measured, command)
        following = lag <= READY_LEAD_M and lag_angle <= READY_LEAD_RAD
        tip_offset = (Rotation.from_rotvec(turn)*rotation).apply(self.local_ends[0])[2]
        goal = self.mouths[:, 2].max()+self.transit_margin-tip_offset
        if self.ready_stage == 'lift':
            if goal > self.upper[2]:
                return 'Transit height is outside the workspace; holding. B recomputes grasps'
            remaining = goal-command[2]
            if remaining > 1e-6:
                if following:
                    command[2] += min(remaining, READY_LIFT_SPEED*dt)
            elif lag <= READY_POSITION_TOLERANCE_M:
                self.ready_stage = 'upright'
            return 'Automatic lift to transit height; B stops'
        angle = np.linalg.norm(turn)
        if angle > 1e-4 and following:
            step = Rotation.from_rotvec(turn*min(1., READY_TURN_SPEED*dt/angle))
            command[3:] = (step*rotation).as_quat()
        if angle <= np.deg2rad(.5) and lag <= READY_POSITION_TOLERANCE_M and lag_angle <= READY_ANGLE_TOLERANCE_RAD:
            law, options = ((PourLaw, dict(height=self.transit_margin)) if self.pouring else
                            (InsertionLaw, dict(transit_margin=self.transit_margin,
                                                tube_radius=self.scene['tube']['tip_radius_m'])))
            self.core = law(
                *self.held_endpoints(measured), measured, command, self.openings,
                [cup['weight'] for cup in self.scene['cups']], self.scene['camera_right_world'],
                self.lower, self.upper, speed=self.speed, **options)
            self.ready_stage = None
            return 'Upright at transit height; center stick, then steer'
        return 'Automatic turn to upright; B stops'

    def _steer(self, stick, dt, measured, joints, flange_to_ee):
        lag, lag_angle = _pose_error(measured, self.core.pose)
        if lag > CARRY_LEAD_M or lag_angle > CARRY_LEAD_RAD:
            return 'Waiting for the arm to catch up'
        before = deepcopy(self.core)
        travel = self.core.push(stick, dt)
        position = self.core.pose[:3]
        if np.any(position < self.lower) or np.any(position > self.upper):
            self.core = before
            return 'Workspace limit; steer back'
        if joints is not None and travel > 0.:
            # A round tube locks only its own axis, so the hand may turn about it.
            free = travel*self.core.free_turn_share
            if free > 0.:
                self.core.turn += turn_step(joints, flange_to_ee, self.local_ends[0], free)
        name = self.scene['cups'][self.core.active]['object_name']
        if not self.core.locked:
            return f'Steer to {name}; B recomputes grasps'
        if self.pouring:
            return f'Pouring into {name}: tilted {np.degrees(self.core.commanded_tilt_rad):.0f} deg; steer away to stop'
        return f'Inserting into {name}: {self.core.alpha:.0%} of the way down; steer away to withdraw'

    def step(self, stick, dt, measured_pose, *, openings=None, joints=None, flange_to_ee=None):
        """One servo tick. ``openings`` are the latest accepted cup measurements."""
        measured = _pose(measured_pose)
        stick = np.asarray(stick, dtype=float)
        if stick.shape != (2,) or not np.isfinite(stick).all() or not np.isfinite(dt) or not 0. < dt <= .1:
            raise ValueError('Insertion requires finite 2D input and a control period in (0, .1] s')
        distance, angle = _pose_error(measured, self.pose)
        if distance > .02 or angle > .12:
            raise ValueError(f'Robot has not followed insertion command: {distance*1000:.1f} mm, {angle:.3f} rad')
        # A cup being entered stays where it was: the hand and tube hide it.
        if openings is not None and (self.core is None or not self.core.locked):
            changed = any(new is not old for new, old in zip(openings, self.openings, strict=True))
            self.openings = list(openings)
            if changed and self.core is not None:
                self.core.set_openings(self.openings)
        automatic = self.ready_stage is not None
        message = (self._get_ready(measured, dt) if automatic else
                   self._steer(stick, dt, measured, joints, flange_to_ee))
        return dict(pose=self.pose, phase=self.phase, selected=self.selected, confidence=self.beliefs,
                    gripper=None, warning=message, tip_command=self.tip_command,
                    ready_finished=automatic and self.ready_stage is None)
