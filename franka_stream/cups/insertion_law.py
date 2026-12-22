"""The paper's carrying and insertion law for any number of measured openings.

ReKepLab/ReKep/tulip_control.py, the controller behind the paper's Fig. 3, is
used unchanged for Eqs. (1) and (4)-(6), the unlock rule and the switch blend.
This subclass only replaces what was fixed for two simulated vases: Table II and
Eq. (7) set the scales from each opening, Eq. (2) gives the belief, and the turn
about the upright tube is free.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from ReKepLab.ReKep.goal_belief import GoalBelief
from ReKepLab.ReKep.point_anchored_control import activation, contraction
from ReKepLab.ReKep.tulip_control import LOCK_ALPHA, TulipControl

FLOOR_GAP_M = .022
# Radial allowance for errors of the measured opening and tube tip (m_loc).
LOCALIZATION_M = .008


def opening_scales(radius, tube_radius, transit, rim, goal):
    """Table II and Eq. (7): action and centering scales of one opening."""
    free = radius-tube_radius-LOCALIZATION_M
    if free <= 0.:
        raise ValueError(f'Opening radius {radius*1000:.0f} mm leaves no room for this tube')
    if not goal < rim < transit:
        raise ValueError('The goal must lie below the rim and transit above it')
    crossing = radius*np.sqrt(-np.log((transit-rim)/(transit-goal)))
    centering = radius
    if crossing*contraction(crossing, centering) > free:
        centering = crossing/np.sqrt(-np.log1p(-np.sqrt(free/crossing)))
    return radius, centering


class InsertionLaw(TulipControl):
    def __init__(self, tip, top, measured, command, openings, priors, camera_right, lower, upper, *,
                 speed, transit_margin, tube_radius):
        self.openings, self.tube_radius = list(openings), float(tube_radius)
        self.goal_belief = GoalBelief(priors)
        self.turn = 0.
        super().__init__(tip, top, measured, None, None, camera_right, lower, upper, speed=speed,
                         transit_clearance=transit_margin, bottom_clearance=FLOOR_GAP_M,
                         previous_command=command)
        self.evidence = np.zeros(len(self.openings))  # Unused: Eq. (2) keeps its own.

    def _set_targets(self, mouths, bases):
        self.mouths = np.array([item['center'] for item in self.openings], dtype=float)
        self.safe_height = self.mouths[:, 2].max()+self.transit_clearance
        self.bottom_heights = np.array([item['floor_z'] for item in self.openings])+self.bottom_clearance
        self.action_scale, self.centering_scale = np.transpose([
            opening_scales(item['radius_m'], self.tube_radius, self.safe_height, rim, goal)
            for item, rim, goal in zip(self.openings, self.mouths[:, 2], self.bottom_heights)])

    def set_openings(self, openings):
        """Use moved cups from the next push on, without a jump of the command."""
        self.openings = list(openings)
        self._set_targets(None, None)
        self._start_blend()

    @property
    def alpha(self):
        return float(activation(self.distances[self.active], self.action_scale[self.active], 2))

    @property
    def beta(self):
        return float(contraction(self.distances[self.active], self.centering_scale[self.active]))

    def tip_height(self, i, r):
        return self.safe_height+(self.bottom_heights[i]-self.safe_height)*activation(r, self.action_scale[i], 2)

    def nominal_tip(self, i, u):
        center = self.mouths[i, :2]
        offset = np.asarray(u)-center
        radius = np.linalg.norm(offset)
        return np.r_[center+contraction(radius, self.centering_scale[i])*offset, self.tip_height(i, radius)]

    def _nominal_key(self):
        return self.nominal_tip(self.active, self.u), Rotation.from_euler('z', self.turn)*self._upright

    def _advance_cursor(self, stick, dt, *, limit_magnitude=True):
        self._from = self.u.copy()
        return super()._advance_cursor(stick, dt, limit_magnitude=True)

    def _update_beliefs(self):
        start = getattr(self, '_from', self.u)
        self.beliefs = self.goal_belief.update(start, self.u, self.mouths[:, :2])

    def push(self, stick, dt):
        """Advance one servo tick; return the commanded planar travel in meters."""
        self.step(stick, dt, None, None)
        return float(np.linalg.norm(self.u-self._from))

    @property
    def free_turn_share(self):
        """1 far from the active opening, 0 once its action begins."""
        return max(0., 1.-self.alpha/LOCK_ALPHA)
