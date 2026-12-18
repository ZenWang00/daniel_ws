"""Two-dimensional shared control of fixed, world-frame grasp candidates."""

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .grasp_capture import CaptureRoute
else:
    from grasp_capture import CaptureRoute


GRASP_POSITION_TOLERANCE_M = 0.005


def _rotate_towards(current, target, fraction):
    """Shortest-path quaternion interpolation, in xyzw order."""
    start = Rotation.from_quat(current)
    difference = start.inv() * Rotation.from_quat(target)
    return (start * Rotation.from_rotvec(fraction * difference.as_rotvec())).as_quat()


class CupPairControl:
    """One approach attempt. All positions are in metres, and dt is in seconds."""

    def __init__(self, pregrasp_poses, grasp_poses, weights, camera_right_world,
                 *, approach_speed=0.14, capture_speed=0.04,
                 distance_scale=0.10, evidence_gain=30., switch_margin=0.10):
        self.pre = np.array(pregrasp_poses, dtype=float, copy=True)
        self.close = np.array(grasp_poses, dtype=float, copy=True)
        self.weights = np.asarray(weights, dtype=float)
        if self.pre.ndim != 2 or self.pre.shape[1] != 7 or len(self.pre) < 1 or self.close.shape != self.pre.shape:
            raise ValueError('Expected matching arrays of [x,y,z,qx,qy,qz,qw] pregrasp and grasp poses')
        if not np.isfinite([self.pre, self.close]).all():
            raise ValueError('Grasp poses must be finite')
        if self.weights.shape != (len(self.pre),) or not np.isfinite(self.weights).all() or np.any(self.weights <= 0):
            raise ValueError('Each grasp must have a positive weight')
        if min(approach_speed, capture_speed, distance_scale, evidence_gain) <= 0:
            raise ValueError('Distances, speeds and evidence gain must be positive')
        self.approach_speed = approach_speed
        self.capture_speed = capture_speed
        self.distance_scale = distance_scale
        self.evidence_gain = evidence_gain
        self.switch_margin = switch_margin
        for poses in (self.pre, self.close):
            poses[:, 3:] = Rotation.from_quat(poses[:, 3:]).as_quat()
        right = np.asarray(camera_right_world, dtype=float)[:2]
        if right.shape != (2,) or not np.isfinite(right).all() or np.linalg.norm(right) < 1e-6:
            raise ValueError('Camera right must have a valid table-plane projection')
        right = right / np.linalg.norm(right)
        self.table_mapping = np.column_stack((right, [-right[1], right[0]]))
        self.confidence = self.weights / self.weights.sum()
        self.current_index = None
        self.locked_index = None
        self._initial_distances = None
        self._previous_xy_target = None
        self.capture_route = None

    def _confidence_update(self, next_distances):
        # Cumulative signed distance progress telescopes. Use measured progress plus
        # this tick's command so a stalled arm cannot accumulate fictitious evidence.
        log_score = (np.log(self.weights) - self._initial_distances / self.distance_scale
                     + self.evidence_gain * (self._initial_distances - next_distances))
        score = np.exp(log_score - log_score.max())
        self.confidence = score / score.sum()
        best = int(self.confidence.argmax())
        if (self.current_index is None or
                self.confidence[best] - self.confidence[self.current_index] > self.switch_margin):
            self.current_index = best

    def step(self, u, measured_ee_pose, dt):
        """Return the next world pose and the locked candidate index, or None.

        u is [screen right, screen forward], after dead-zone and deadman handling.
        The operator retains planar control until a separate A press commits a grasp.
        """
        measured = np.asarray(measured_ee_pose, dtype=float)
        u = np.asarray(u, dtype=float)
        if measured.shape != (7,) or u.shape != (2,) or not np.isfinite(measured).all() or not np.isfinite(u).all():
            raise ValueError('Expected a finite measured pose and two joystick components')
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Control period must be finite and positive')
        desired = measured.copy()
        dxy = self.close[:, :2] - measured[:2]
        distances = np.linalg.norm(dxy, axis=1)
        if self._initial_distances is None:
            self._initial_distances = distances.copy()
            self._initial_z = measured[2]
        if not np.any(u):
            self._previous_xy_target = None
            self._confidence_update(distances)
            return desired, None

        displacement = self.table_mapping @ (u / max(1., np.linalg.norm(u))) * self.approach_speed * dt
        next_distances = np.linalg.norm(dxy - displacement, axis=1)
        self._confidence_update(next_distances)
        # A measured-relative 7 mm command every tick leaves the OSC with at most
        # 7 mm of position error to drive against bias/load. Retain the unexecuted
        # part of the previous target only along the *current* commanded direction.
        # Release/reversal discards the lead, and it cannot grow beyond 3 cm.
        direction = displacement / np.linalg.norm(displacement)
        magnitude = min(1., np.linalg.norm(u))
        lead = 0. if self._previous_xy_target is None else np.clip(
            np.dot(self._previous_xy_target - measured[:2], direction), 0., .03 * magnitude)
        length = np.linalg.norm(displacement) + lead
        desired[:2] += length * direction
        progress = distances - np.linalg.norm(dxy - length * direction, axis=1)
        fraction = np.clip(progress / np.maximum(distances, 1e-6), -1., 1.)
        desired[2] += np.dot(self.confidence * fraction, self.close[:, 2] - measured[2])
        # Moving away can raise the gripper back to its starting height.
        if np.max(self.close[:, 2]) <= self._initial_z:
            desired[2] = min(desired[2], self._initial_z)
        i = self.current_index
        desired[3:] = _rotate_towards(measured[3:], self.close[i, 3:], max(fraction[i], 0.))

        self._previous_xy_target = desired[:2].copy()
        return desired, None

    def begin_capture(self, measured, index):
        """Freeze the measured start, the chosen pregrasp and the grasp at the A edge."""
        self.capture_route = CaptureRoute(measured, self.pre[index], self.close[index])
        self.locked_index = index
        self._previous_xy_target = None

    def cancel_capture(self):
        self.locked_index = None
        self.capture_route = None
        self._previous_xy_target = None

    @property
    def selected_pose(self):
        if self.capture_route is not None:
            return self.capture_route.grasp
        return self.close[self.current_index]

    def advance_to_grasp(self, measured, dt):
        return self.capture_route.advance(measured, dt, self.capture_speed,
                                          position_tolerance=GRASP_POSITION_TOLERANCE_M)
