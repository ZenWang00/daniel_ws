"""The hand may turn about an upright tube; the tube, its tip and its height may not notice."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cups.hand_turn import LOWER, MOVING, UPPER, MAX_TURN_PER_M, arm_jacobian, turn_step
from cups.insertion import InsertionControl, TRANSIT_MARGIN_M, build_scene
from test_cups_insertion import opening

# Measured together on the robot when the tube had just been stood up (session ie5ulf80).
JOINTS = np.array([2.03297472, -0.807688415, -2.86693573, -1.409989595, -2.034952641, 0.750525475, -0.399403989])
POSE = np.array([0.211874694, -0.61922878, 0.429800749,
                 -0.47719573, -0.01695677, 0.873794271, -0.092088412])
F_T_EE = np.array([[0.707106786, 0.707106776, 0.0, 0.0],
                   [-0.707106776, 0.707106786, -0.0, 0.0],
                   [-0.0, 0.0, 1.0, 0.103399999],
                   [0.0, 0.0, 0.0, 1.0]])
# Session of 15:39: arm nearly straight after standing the tube up. The joints were
# not logged here; they follow from the closing pose with joint 3 held.
STRETCHED = (np.array([1.732629, -.877167, -2.864226, -1.043067, -.482348, .985203, .508587]),
             np.array([.11318291, -.573276758, .236829762, .799081508, -.394901786, -.411860472, -.189452566]))
SPEED, DT = .01, .02


def follow(q, pose):
    """The robot's own inverse kinematics as logged: joint 3 stays where it was."""
    q, target = q.copy(), Rotation.from_quat(pose[3:])
    for _ in range(20):
        ee, jacobian = arm_jacobian(q, F_T_EE)
        error = np.r_[pose[:3]-ee[:3, 3], (target*Rotation.from_matrix(ee[:3, :3]).inv()).as_rotvec()]
        if np.linalg.norm(error) < 1e-8:
            return q
        move = np.linalg.lstsq(jacobian[:, MOVING], error, rcond=None)[0]
        q[MOVING] += move*min(1., .05/np.linalg.norm(move))
    return None  # The arm is straight: no joint motion reaches this pose.


def control(cup_xy=(2., 2.), pose=POSE):
    """An upright tube at transit height in the recorded hand, far from the only cup unless placed near."""
    tip = pose[:3]-[0., 0., .18]
    tube = dict(tip=tip, top=tip+[0., 0., .28], length_m=.28, radius_m=.008, tip_radius_m=.008)
    rim = tip[2]-TRANSIT_MARGIN_M
    scene = build_scene([dict(object_name='cup_01', mask_id=1, weight=1.)],
                        dict(cup_01=opening(cup_xy, rim=rim, floor=rim-.08)), tube, pose, [1., 0., 0.],
                        pose[:3], Rotation.from_quat(pose[3:]).apply([0., 1., 0.]))
    c = InsertionControl(scene, [-1., -1.5, .02], [2.5, 2.5, .9], SPEED)
    while not c.step([0., 0.], DT, pose)['ready_finished']:
        pass
    return c


def push(c, direction, distance, free, start=(JOINTS, POSE)):
    """Steer straight for ``distance`` meters or until the arm cannot follow."""
    q, pose, fastest = start[0].copy(), start[1].copy(), 0.
    stick = np.linalg.solve(c.core.table_mapping, direction)
    for _ in range(round(distance/SPEED/DT)):
        extra = dict(joints=q, flange_to_ee=F_T_EE) if free else {}
        pose = c.step(stick, DT, pose, **extra)['pose']
        moved = follow(q, pose)
        if moved is None or np.any(moved < LOWER) or np.any(moved > UPPER):
            return None, pose, fastest
        fastest = max(fastest, np.abs(moved-q).max()/DT)
        q = moved
    return q, pose, fastest


def test_forward_kinematics_and_jacobian_match_the_robot():
    ee, jacobian = arm_jacobian(JOINTS, F_T_EE)
    np.testing.assert_allclose(ee[:3, 3], POSE[:3], atol=1e-5)
    assert (Rotation.from_matrix(ee[:3, :3])*Rotation.from_quat(POSE[3:]).inv()).magnitude() < 1e-4
    for i in range(7):
        ahead = arm_jacobian(JOINTS+1e-6*np.eye(7)[i], F_T_EE)[0]
        np.testing.assert_allclose((ahead[:3, 3]-ee[:3, 3])/1e-6, jacobian[:3, i], atol=1e-5)
        turn = (Rotation.from_matrix(ahead[:3, :3])*Rotation.from_matrix(ee[:3, :3]).inv()).as_rotvec()
        np.testing.assert_allclose(turn/1e-6, jacobian[3:, i], atol=1e-5)


@pytest.mark.parametrize('joints,at', [(JOINTS, POSE), STRETCHED])
def test_outward_push_that_straightened_the_arm_now_completes(joints, at):
    outward = np.array([0., -1.])
    q, _, fastest = push(control(pose=at), outward, .2, False, (joints, at))
    assert q is None and fastest > np.deg2rad(30.)
    c = control(pose=at)
    start = c.held_endpoints(at)
    q, pose, fastest = push(c, outward, .2, True, (joints, at))
    assert q is not None and fastest < np.deg2rad(20.)
    tip, top = c.held_endpoints(pose)
    np.testing.assert_allclose(tip[:2]-start[0, :2], .2*outward, atol=.002)
    assert (top-tip)[2]/np.linalg.norm(top-tip) > np.cos(np.deg2rad(.1))
    turned = (Rotation.from_quat(pose[3:])*Rotation.from_quat(at[3:]).inv()).as_rotvec()
    assert abs(turned[2]) > np.deg2rad(15.) and np.linalg.norm(turned[:2]) < 1e-3


def test_turn_leaves_the_tube_path_unchanged():
    direction = np.array([1., 1.])/np.sqrt(2.)
    fixed, free = control(), control()
    _, a, _ = push(fixed, direction, .1, free=False)
    _, b, _ = push(free, direction, .1, free=True)
    assert (Rotation.from_quat(a[3:])*Rotation.from_quat(b[3:]).inv()).magnitude() > np.deg2rad(3.)
    np.testing.assert_allclose(fixed.held_endpoints(a), free.held_endpoints(b), atol=.002)


def test_released_stick_does_not_turn_the_hand():
    c = control()
    push(c, np.array([0., -1.]), .02, free=True)
    pose, turn = c.pose, c.core.turn
    for _ in range(50):
        c.step([0., 0.], DT, pose, joints=JOINTS, flange_to_ee=F_T_EE)
    np.testing.assert_array_equal(c.pose, pose)
    assert c.core.turn == turn != 0.


def test_turn_is_fixed_once_insertion_activates():
    tip = POSE[:2]
    c = control(cup_xy=tip+[.05, 0.])
    push(c, np.array([1., 0.]), .03, free=True)
    assert c.core.turn == 0.


@pytest.mark.parametrize('distance', [0., 2e-4])
def test_turn_rate_is_bounded_by_tip_travel(distance):
    near_straight = JOINTS.copy()
    near_straight[3] = UPPER[3]-.05
    tip = [0., 0., .18]
    assert abs(turn_step(near_straight, F_T_EE, tip, distance)) <= MAX_TURN_PER_M*distance+1e-15
