"""Shared planar cursor, radial kernels and rigid post-grasp pose mapping."""

import numpy as np
from scipy.spatial.transform import Rotation


def activation(r, sigma, power):
    return np.exp(-np.power(np.asarray(r) / sigma, power))


def contraction(r, sigma):
    # expm1 retains accuracy near the anchor.
    return np.square(np.expm1(-np.square(np.asarray(r) / sigma)))


def vector(value, shape):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"Expected finite coordinates of shape {shape}")
    return result.copy()


class PointAnchoredControl:
    """Subclasses supply the nominal world-space key position and orientation."""

    def __init__(self, key_position, key_rotation, measured_tcp, camera_right_world,
                 bounds_min, bounds_max, speed, previous_command):
        tcp_rotation = Rotation.from_quat(measured_tcp[3:])
        self._tcp_in_key = key_rotation.inv() * tcp_rotation
        self.key_to_tcp = np.eye(4)
        self.key_to_tcp[:3, :3] = self._tcp_in_key.as_matrix()
        self.key_to_tcp[:3, 3] = key_rotation.inv().apply(measured_tcp[:3] - key_position)
        self._key_in_tcp = tcp_rotation.inv().apply(key_position - measured_tcp[:3])
        self.pose = measured_tcp.copy() if previous_command is None else vector(previous_command, (7,))

        right = vector(camera_right_world, (3,))[:2]
        if np.linalg.norm(right) < 1e-8:
            raise ValueError("Camera right axis needs a horizontal component")
        right /= np.linalg.norm(right)
        self.table_mapping = np.column_stack((right, [-right[1], right[0]]))
        self.bounds_min = vector(np.asarray(bounds_min)[:2], (2,))
        self.bounds_max = vector(np.asarray(bounds_max)[:2], (2,))
        if np.any(self.bounds_min >= self.bounds_max):
            raise ValueError("Empty cursor workspace")
        if not np.isfinite(speed) or speed <= 0.:
            raise ValueError("Speed must be finite and positive")
        self.speed = speed
        self.u = np.clip(key_position[:2], self.bounds_min, self.bounds_max)

    def _advance_cursor(self, stick, dt, *, limit_magnitude=False):
        stick = np.clip(vector(stick, (2,)), -1., 1.)
        if limit_magnitude:
            stick /= max(1., np.linalg.norm(stick))
        if not np.isfinite(dt) or dt <= 0.:
            raise ValueError("Expected a positive control period in seconds")
        next_u = np.clip(self.u + self.speed * dt * (self.table_mapping @ stick),
                         self.bounds_min, self.bounds_max)
        travel = np.linalg.norm(next_u - self.u)
        self.u = next_u
        return travel

    @property
    def _key_command(self):
        return self.pose[:3] + Rotation.from_quat(self.pose[3:]).apply(self._key_in_tcp)

    def _nominal_key(self):
        raise NotImplementedError

    def _nominal_tcp(self):
        position, rotation = self._nominal_key()
        return position + rotation.apply(self.key_to_tcp[:3, 3]), rotation * self._tcp_in_key

    def _start_blend(self):
        # Preserve the last command across entry/switch, including any tracking error.
        position, rotation = self._nominal_tcp()
        self._position_error = self.pose[:3] - position
        self._rotation_error = (rotation.inv() * Rotation.from_quat(self.pose[3:])).as_rotvec()
        required = 1.5 * max(np.linalg.norm(self._position_error) / 2.2,
                             np.linalg.norm(self._rotation_error) / 15.)
        self.blend_length = float(np.clip(required, .02, .15))
        self.blend_travel = 0.

    def _advance_blend(self, travel):
        self.blend_travel += travel
        x = float(np.clip(self.blend_travel / self.blend_length, 0., 1.))
        weight = 1. - x * x * (3. - 2. * x)
        position, rotation = self._nominal_tcp()
        rotation = rotation * Rotation.from_rotvec(weight * self._rotation_error)
        self.pose = np.r_[position + weight * self._position_error, rotation.as_quat()]
        return self.pose.copy()
