"""V4 point-anchored Stage 2 controller for two upright vase openings.

All positions are world coordinates in metres. The commanded TCP pose uses
xyzw quaternions. The only integrated operator state is the virtual cursor.
"""

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .point_anchored_control import PointAnchoredControl, activation, contraction, vector as _vector
else:
    from point_anchored_control import PointAnchoredControl, activation, contraction, vector as _vector

PLANNED_STICK_SPEED_MPS = .14
NOMINAL_SCALE = .18
SIGMA_XY = .72 * NOMINAL_SCALE
SIGMA_Z = .42 * NOMINAL_SCALE
DISTANCE_SCALE = .15
MEMORY_LENGTH = .10
EVIDENCE_GAIN = 25.
LOCK_ALPHA = .05
SWITCH_MARGIN = .10
UNLOCK_RADIUS = SIGMA_Z * np.sqrt(-np.log(LOCK_ALPHA))


def alpha(r):
    """Insertion activation at a virtual horizontal distance r."""
    return activation(r, SIGMA_Z, 2)


def beta(r):
    """Horizontal contraction; expm1 retains accuracy near the anchor."""
    return contraction(r, SIGMA_XY)


def physical_radius(r):
    return np.asarray(r) * beta(r)


def _stem_rotation(stem_axis, tcp_rotation):
    """Use the line between endpoints for Z and a gripper axis to resolve yaw."""
    tcp_axes = tcp_rotation.as_matrix()
    # Either the gripper X or Y axis spans a plane with the stem.
    hint = tcp_axes[:, np.argmin(np.abs(stem_axis @ tcp_axes[:, :2]))]
    lateral = np.cross(stem_axis, hint)
    lateral /= np.linalg.norm(lateral)
    return Rotation.from_matrix(np.column_stack((np.cross(lateral, stem_axis), lateral, stem_axis)))


class TulipControl(PointAnchoredControl):
    def __init__(self, stem_bottom, stem_top, tcp_pose, mouths, bases,
                 camera_right_world, bounds_min, bounds_max, *,
                 speed=.14, transit_clearance=.085, bottom_clearance=.022,
                 previous_command=None):
        bottom = _vector(stem_bottom, (3,))
        axis = _vector(stem_top, (3,)) - bottom
        axis_length = np.linalg.norm(axis)
        if not np.isfinite(axis_length) or axis_length <= 0.:
            raise ValueError("The pre-grasped stem axis must be finite and nonzero")
        measured_tcp = _vector(tcp_pose, (7,))
        tcp_rotation = Rotation.from_quat(measured_tcp[3:])
        axis = axis / axis_length
        key_rotation = _stem_rotation(axis, tcp_rotation)
        # Capture Tkey^-1 Ttcp once at grasp closure. For nominal control keep
        # the initial horizontal heading while commanding a vertical stem.
        super().__init__(bottom, key_rotation, measured_tcp, camera_right_world,
                         bounds_min, bounds_max, speed, previous_command)
        key_x = key_rotation.apply([1., 0., 0.])
        yaw = np.arctan2(key_x[1], key_x[0])
        self._upright = Rotation.from_euler("z", yaw)
        if not np.isfinite([transit_clearance, bottom_clearance]).all() or min(
                transit_clearance, bottom_clearance) <= 0.:
            raise ValueError("Clearances must be finite and positive")
        self.transit_clearance = transit_clearance
        self.bottom_clearance = bottom_clearance
        self._set_targets(mouths, bases)
        self.evidence = np.zeros(2)
        self._update_beliefs()
        self.active = int(self.beliefs.argmax())
        self._start_blend()

    def _set_targets(self, mouths, bases):
        self.mouths = _vector(mouths, (2, 3))
        self.bases = _vector(bases, (2, 3))
        self.safe_height = self.mouths[:, 2].max() + self.transit_clearance
        self.bottom_heights = self.bases[:, 2] + self.bottom_clearance
        if np.any(self.bottom_heights >= self.mouths[:, 2]):
            raise ValueError("Insertion end height must be below each rim")

    @property
    def distances(self):
        return np.linalg.norm(self.u - self.mouths[:, :2], axis=1)

    @property
    def alpha(self):
        return float(alpha(self.distances[self.active]))

    @property
    def beta(self):
        return float(beta(self.distances[self.active]))

    @property
    def locked(self):
        return self.alpha > LOCK_ALPHA

    @property
    def tip_command(self):
        return self._key_command

    def tip_height(self, i, r):
        return self.safe_height + (self.bottom_heights[i] - self.safe_height) * alpha(r)

    def nominal_tip(self, i, u):
        center = self.mouths[i, :2]
        delta = np.asarray(u) - center
        radius = np.linalg.norm(delta)
        return np.r_[center + beta(radius) * delta, self.tip_height(i, radius)]

    def _nominal_key(self):
        return self.nominal_tip(self.active, self.u), self._upright

    def _update_beliefs(self):
        # Equal fixed VLM priors contribute the same additive log weight.
        logits = -self.distances / DISTANCE_SCALE + EVIDENCE_GAIN * self.evidence
        weights = np.exp(logits - logits.max())
        self.beliefs = weights / weights.sum()

    def step(self, stick, dt, mouths, bases):
        """Advance one sample; zero clamped travel freezes the last command and beliefs."""
        self._set_targets(mouths, bases)
        previous = self.distances
        travel = self._advance_cursor(stick, dt)
        if travel == 0.:
            return self.pose.copy()
        fraction = -np.expm1(-travel / MEMORY_LENGTH)
        directional_gain = (previous - self.distances) / travel
        self.evidence += fraction * (MEMORY_LENGTH * directional_gain - self.evidence)
        self._update_beliefs()
        best = int(self.beliefs.argmax())
        if (best != self.active and not self.locked and
                self.beliefs[best] - self.beliefs[self.active] > SWITCH_MARGIN):
            self.active = best
            self._start_blend()
            return self.pose.copy()

        return self._advance_blend(travel)
