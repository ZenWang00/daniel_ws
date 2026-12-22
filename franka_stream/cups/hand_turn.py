"""Choose the hand's turn about the vertical through a held tube's tip.

An upright tube fixes only one axis, so the turn about it is free. A grasp from
the far side of the tube keeps the wrist beyond it; with a fixed turn the arm
soon runs out of reach, the elbow straightens and the joints race. The turn goes
to where the elbow stays bent and the joints stay away from their limits.

Franka's Cartesian interface keeps joint 3 where it was (checked on logged
joints in session ie5ulf80), so it is left out of the available motion. Freeing
it would not extend the reach: the hand pose alone fixes the wrist position.
"""
import numpy as np
from scipy.spatial.transform import Rotation

# Franka's published FR3 joint frames (a, d, alpha) and flange offset.
JOINT_FRAMES = ((0., .333, 0.), (0., 0., -np.pi/2), (0., .316, np.pi/2), (.0825, 0., np.pi/2),
                (-.0825, .384, -np.pi/2), (0., 0., np.pi/2), (.088, 0., np.pi/2))
FLANGE_M = .107
LOWER = np.array([-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, .4398, -3.0508])
UPPER = np.array([2.9007, 1.8361, 2.9007, -.1169, 2.8763, 4.6216, 3.0508])
MOVING = [0, 1, 3, 4, 5, 6]
ELBOW = 3
ELBOW_WEIGHT = 1.2
# Turn per meter of tip travel. The core follows at most 8 rad/m.
TURN_GAIN, MAX_TURN_PER_M = 12., 7.


def arm_jacobian(q, flange_to_ee):
    """Return the EE transform and its 6x7 world Jacobian (linear, angular)."""
    frame, axes = np.eye(4), []
    for (a, d, alpha), angle in zip(JOINT_FRAMES, q):
        step = np.eye(4)
        step[:3, :3] = Rotation.from_euler('XZ', [alpha, angle]).as_matrix()
        step[:3, 3] = [a, -d*np.sin(alpha), d*np.cos(alpha)]
        frame = frame @ step
        axes.append((frame[:3, 2], frame[:3, 3]))
    flange = np.eye(4)
    flange[2, 3] = FLANGE_M
    ee = frame @ flange @ np.asarray(flange_to_ee, dtype=float)
    return ee, np.array([np.r_[np.cross(z, ee[:3, 3]-origin), z] for z, origin in axes]).T


def discomfort_gradient(q):
    """Slope of a cost that grows near joint limits and as the elbow straightens."""
    middle, half = (LOWER+UPPER)/2., (UPPER-LOWER)/2.
    slope = 4.*((q-middle)/half)**3/half
    slope[ELBOW] += 2.*ELBOW_WEIGHT*max(q[ELBOW]-middle[ELBOW], 0.)
    return slope


def turn_step(q, flange_to_ee, tip_in_ee, distance):
    """World-vertical turn in rad for ``distance`` meters of tip travel."""
    q = np.asarray(q, dtype=float)
    ee, jacobian = arm_jacobian(q, flange_to_ee)
    lever = ee[:3, :3] @ np.asarray(tip_in_ee, dtype=float)
    tip = jacobian[:3]+np.cross(jacobian[3:].T, lever).T
    held = np.vstack((tip, jacobian[3:5]))[:, MOVING]
    # The one joint motion that keeps the tip in place and the tube upright.
    free = np.linalg.svd(held)[2][-1]
    turn = -TURN_GAIN*(discomfort_gradient(q)[MOVING] @ free)*(jacobian[5, MOVING] @ free)
    return float(np.clip(turn, -MAX_TURN_PER_M, MAX_TURN_PER_M))*distance
