"""Check before grasping that the arm can carry a vessel to every cup and empty it.

A half turn of the hand is the same grasp, but the tilt then turns joint 7 the
other way: one of the two can stop halfway. Franka's Cartesian interface keeps
joint 3 where it was (see ``hand_turn.py``), so only the other six move here.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .hand_turn import LOWER, MOVING, UPPER, arm_jacobian
from .kinematics import InvalidGrasp
from .pouring_law import MAX_TILT_RAD

MINIMUM_MARGIN_RAD = .1
STEP_M, STEP_RAD = .02, np.deg2rad(3.)


def _follow(q, position, rotation, flange_to_ee):
    for _ in range(60):
        ee, jacobian = arm_jacobian(q, flange_to_ee)
        error = np.r_[position-ee[:3, 3], (rotation*Rotation.from_matrix(ee[:3, :3]).inv()).as_rotvec()]
        if np.linalg.norm(error) < 1e-4:
            return q
        jacobian = jacobian[:, MOVING]
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T+1e-6*np.eye(6), error)
        q = q.copy()
        q[MOVING] += step*min(1., .15/np.abs(step).max())
    raise InvalidGrasp('out of reach')


def _between(start, end, step):
    count = max(1, int(np.ceil(np.linalg.norm(end-start)/step)))
    return [start+(end-start)*i/count for i in range(1, count+1)]


def pour_margin(q, hand_pose, flange_to_ee, spout, ahead, height, mouths, lower, upper):
    """Smallest joint-limit distance in rad while lifting, carrying and tilting over each cup.

    ``height`` is that of the spout during carrying. Raises InvalidGrasp when a
    part is out of reach, outside the workspace or too close to a joint limit.
    """
    q, hand_pose = np.array(q, dtype=float), np.asarray(hand_pose, dtype=float)
    spout, forward = np.asarray(spout, dtype=float), np.asarray(ahead, dtype=float)-spout
    grasp, offset = Rotation.from_quat(hand_pose[3:]), hand_pose[:3]-spout
    axis = np.cross([0., 0., 1.], forward)
    axis /= np.linalg.norm(axis)
    smallest = np.inf

    def visit(q, at, tilt, part):
        nonlocal smallest
        turn = Rotation.from_rotvec(axis*tilt)
        position = at+turn.apply(offset)
        if np.any(position < lower) or np.any(position > upper):
            raise InvalidGrasp(f'{part}: hand leaves the workspace')
        try:
            q = _follow(q, position, turn*grasp, flange_to_ee)
        except InvalidGrasp as error:
            raise InvalidGrasp(f'{part}: {error}') from None
        margins = np.minimum(q-LOWER, UPPER-q)[MOVING]
        smallest = min(smallest, float(margins.min()))
        if smallest < MINIMUM_MARGIN_RAD:
            raise InvalidGrasp(f'{part}: joint {MOVING[int(margins.argmin())]+1} reaches its limit')
        return q

    raised = np.r_[spout[:2], height]
    for at in _between(spout, raised, STEP_M):
        q = visit(q, at, 0., 'lifting')
    for mouth in np.asarray(mouths, dtype=float):
        there = q
        for at in _between(raised, np.r_[mouth[:2], height], STEP_M):
            there = visit(there, at, 0., 'carrying')
        for tilt in np.linspace(0., MAX_TILT_RAD, int(np.ceil(MAX_TILT_RAD/STEP_RAD))+1)[1:]:
            there = visit(there, at, tilt, f'tilting to {np.degrees(tilt):.0f} deg')
    return smallest
