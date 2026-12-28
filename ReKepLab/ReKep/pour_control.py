"""Spout-anchored control of a pre-grasped pitcher using a planar cursor."""

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .point_anchored_control import PointAnchoredControl, activation, contraction, vector
else:
    from point_anchored_control import PointAnchoredControl, activation, contraction, vector


SIGMA_TILT = .0648
SIGMA_XY = .135
MAX_TILT_RAD = np.deg2rad(94.)
WORLD_UP = np.array([0., 0., 1.])


def alpha(r):
    return activation(r, SIGMA_TILT, 4)


def beta(r):
    return contraction(r, SIGMA_XY)


def physical_radius(r):
    return np.asarray(r) * beta(r)


def _unit(direction):
    norm = np.linalg.norm(direction)
    if norm < 1e-8:
        raise ValueError("Vessel up and spout forward must define distinct axes")
    return direction / norm


class PourControl(PointAnchoredControl):
    def __init__(self, spout, vessel_up_world, spout_forward_world, tcp_pose, mouth,
                 camera_right_world, bounds_min, bounds_max, *, pour_height,
                 speed=.025, previous_command=None):
        spout = vector(spout, (3,))
        up = _unit(vector(vessel_up_world, (3,)))
        forward = vector(spout_forward_world, (3,))
        # Grasp frame at the measured spout: X points forward and Z points up.
        side = _unit(np.cross(up, forward))
        key_forward = np.cross(side, up)
        measured_rotation = Rotation.from_matrix(np.column_stack((key_forward, side, up)))
        super().__init__(spout, measured_rotation, vector(tcp_pose, (7,)), camera_right_world,
                         bounds_min, bounds_max, speed, previous_command)

        # Preserve the measured azimuth while starting the nominal map upright.
        self.axis_world = _unit(np.cross(WORLD_UP, forward))
        upright_forward = np.cross(self.axis_world, WORLD_UP)
        self._upright = Rotation.from_matrix(np.column_stack((upright_forward, self.axis_world, WORLD_UP)))
        if not np.isfinite(pour_height) or pour_height <= 0.:
            raise ValueError("Pour height above the mouth must be finite and positive")
        self.pour_height = float(pour_height)
        self.mouth = vector(mouth, (3,))
        self._start_blend()

    @property
    def distance(self):
        return float(np.linalg.norm(self.u - self.mouth[:2]))

    @property
    def alpha(self):
        return float(alpha(self.distance))

    @property
    def beta(self):
        return float(beta(self.distance))

    @property
    def tilt_rad(self):
        """Static nominal tilt at the current cursor position."""
        return MAX_TILT_RAD * self.alpha

    @property
    def commanded_tilt_rad(self):
        """World inclination of the vessel, including any entry correction."""
        key_rotation = Rotation.from_quat(self.pose[3:]) * self._tcp_in_key.inv()
        up = key_rotation.apply(WORLD_UP)
        return float(np.arctan2(np.linalg.norm(up[:2]), up[2]))

    @property
    def spout_command(self):
        return self._key_command

    def _nominal_key(self):
        xy = self.mouth[:2] + self.beta * (self.u - self.mouth[:2])
        position = np.r_[xy, self.mouth[2] + self.pour_height]
        rotation = Rotation.from_rotvec(self.axis_world * self.tilt_rad) * self._upright
        return position, rotation

    def step(self, stick, dt, mouth):
        self.mouth = vector(mouth, (3,))
        travel = self._advance_cursor(stick, dt, limit_magnitude=True)
        if travel == 0.:
            return self.pose.copy()
        return self._advance_blend(travel)
