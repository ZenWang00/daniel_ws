"""The paper's pouring law for any number of measured cups.

ReKepLab/ReKep/pour_control.py, the controller behind the paper's Fig. 4, is used
unchanged for Eqs. (1) and (4)-(6): the spout follows the stick at a fixed height
and the vessel tilts about it, p = 4, up to 94 degrees. Like ``insertion_law.py``
this subclass only replaces what was fixed for one simulated cup: Table II and
Eq. (7) set the scales from each opening, and Eq. (2) chooses among cups.
"""
from pathlib import Path
import sys

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from ReKepLab.ReKep.goal_belief import GoalBelief
from ReKepLab.ReKep.point_anchored_control import activation, contraction
from ReKepLab.ReKep.pour_control import MAX_TILT_RAD, PourControl
from ReKepLab.ReKep.tulip_control import LOCK_ALPHA, SWITCH_MARGIN

from .insertion_law import LOCALIZATION_M

POWER = 4
# Largest tilt while the spout may still be outside the opening (theta_out).
OUTSIDE_TILT_RAD = np.deg2rad(2.)
SPOUT_RADIUS_M = .005
# The stick slows down where one step of it would tilt the vessel faster.
TILT_SPEED = .3


def pour_scales(radius):
    """Table II and Eq. (7): tilt and centering scales of one opening."""
    free = radius-SPOUT_RADIUS_M-LOCALIZATION_M
    if free <= 0.:
        raise ValueError(f'Opening radius {radius*1000:.0f} mm leaves no room for the spout')
    starting = radius*(-np.log(OUTSIDE_TILT_RAD/MAX_TILT_RAD))**(1./POWER)
    centering = radius
    if starting*contraction(starting, centering) > free:
        centering = starting/np.sqrt(-np.log1p(-np.sqrt(free/starting)))
    return radius, centering


class PourLaw(PourControl):
    free_turn_share = 0.  # The spout's direction matters, so the hand keeps its heading.

    def __init__(self, spout, above, ahead, measured, command, openings, priors, camera_right, lower, upper, *,
                 speed, height):
        self.goal_belief = GoalBelief(priors)
        self.beliefs = self.goal_belief.belief.copy()
        self.active = int(self.beliefs.argmax())
        self._set_targets(openings)
        super().__init__(spout, above-spout, ahead-spout, measured, self._target(), camera_right, lower, upper,
                         pour_height=height, speed=speed, previous_command=command)

    def _set_targets(self, openings):
        self.mouths = np.array([item['center'] for item in openings], dtype=float)
        self.scales = np.array([pour_scales(item['radius_m']) for item in openings])

    def _target(self):
        # One height for all cups: the vessel passes over the highest rim.
        return np.r_[self.mouths[self.active, :2], self.mouths[:, 2].max()]

    def set_openings(self, openings):
        """Use moved cups from the next push on, without a jump of the command."""
        self._set_targets(openings)
        self.mouth = self._target()
        self._start_blend()

    @property
    def alpha(self):
        return float(activation(self.distance, self.scales[self.active, 0], POWER))

    @property
    def beta(self):
        return float(contraction(self.distance, self.scales[self.active, 1]))

    @property
    def locked(self):
        return self.alpha > LOCK_ALPHA

    @property
    def tip_command(self):
        return self.spout_command

    def _steepest_tilt(self, reach):
        """Largest tilt per meter of cursor travel within ``reach`` of the cursor."""
        scale = self.scales[self.active, 0]
        r = np.maximum(self.distance+np.linspace(-reach, reach, 5), 0.)/scale
        return float(np.max(MAX_TILT_RAD*POWER*r**(POWER-1)*np.exp(-r**POWER)))/scale

    def push(self, stick, dt):
        """Advance one servo tick; return the commanded planar travel in meters."""
        stick = np.asarray(stick, dtype=float)
        stick = stick/max(1., np.linalg.norm(stick))
        fastest = self._steepest_tilt(self.speed*dt)*self.speed*np.linalg.norm(stick)
        start = self.u.copy()
        travel = self._advance_cursor(stick*min(1., TILT_SPEED/max(fastest, 1e-9)), dt)
        if travel == 0.:
            return 0.
        self.beliefs = self.goal_belief.update(start, self.u, self.mouths[:, :2])
        best = int(self.beliefs.argmax())
        if (best != self.active and not self.locked
                and self.beliefs[best]-self.beliefs[self.active] > SWITCH_MARGIN):
            self.active = best
            self.mouth = self._target()
            self._start_blend()
        else:
            self._advance_blend(travel)
        return float(travel)
