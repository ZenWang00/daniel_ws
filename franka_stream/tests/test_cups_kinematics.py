from pathlib import Path
import os
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.kinematics import CLOSE_BACKOFF_M, hand_grasp_poses, matrix, vector, Validator, InvalidGrasp


def test_graspnet_axes_and_actual_tool_transform_map_fingertip_center():
    center = np.array([.45,.1,.3])
    rotation = Rotation.from_euler("xyz", [.1,-.3,.2]).as_matrix()
    ftcp = np.eye(4); ftcp[:3,:3] = Rotation.from_euler("z", -45, degrees=True).as_matrix(); ftcp[2,3]=.1034
    ftee = np.eye(4); ftee[:3,:3] = Rotation.from_euler("xyz", [.05,.1,-.4]).as_matrix(); ftee[:3,3]=[.01,.02,.08]
    pre, close = hand_grasp_poses(center,rotation,.02,ftcp,ftee)
    close_tcp = matrix(close) @ np.linalg.inv(ftee) @ ftcp
    pre_tcp = matrix(pre) @ np.linalg.inv(ftee) @ ftcp
    # The pregrasp keeps its 7 cm; the closing pose stops 1 cm short of the 2 cm depth.
    np.testing.assert_allclose(close_tcp[:3,3],center+(.02-.01)*rotation[:,0],atol=1e-13)
    np.testing.assert_allclose(pre_tcp[:3,3],center+(.02-.07)*rotation[:,0],atol=1e-13)
    np.testing.assert_allclose(close_tcp[:3,2],rotation[:,0],atol=1e-13)
    np.testing.assert_allclose(close_tcp[:3,1],rotation[:,1],atol=1e-13)
    np.testing.assert_allclose(close_tcp[:3,0],-rotation[:,2],atol=1e-13)
    np.testing.assert_allclose(close_tcp[:3,3]-pre_tcp[:3,3],.06*rotation[:,0],atol=1e-13)


@pytest.mark.parametrize("depth,rotation", [(0,np.eye(3)),(.02,np.zeros((3,3))),(.02,np.diag([-1,1,1]))])
def test_invalid_geometry_never_becomes_an_ee_target(depth,rotation):
    with pytest.raises(InvalidGrasp): hand_grasp_poses([.4,0,.3],rotation,depth,np.eye(4),np.eye(4))


@pytest.fixture
def real_model():
    pin = pytest.importorskip("pinocchio")
    paths = [os.environ.get("DANIEL_CUPS_URDF", ""), "/opt/daniel/fr3_hand.urdf", "/tmp/daniel-cups-fr3-model/fr3_hand.urdf"]
    path = next((p for p in paths if p and Path(p).is_file()), None)
    if path is None:
        pytest.skip("Pinned FR3 Hand URDF not installed; run these integration checks in runtime image")
    model = pin.buildModelFromUrdf(path)
    q = pin.neutral(model)
    arm = [0,-.3,0,-1.8,0,1.5,.7]
    for i,value in enumerate(arm,1): q[model.joints[model.getJointId(f"fr3_joint{i}")].idx_q] = value
    for i in (1,2): q[model.joints[model.getJointId(f"fr3_finger_joint{i}")].idx_q] = .04
    data = model.createData(); pin.framesForwardKinematics(model,data,q)
    flange = data.oMf[model.getFrameId("fr3_link8")].homogeneous.copy()
    tcp = data.oMf[model.getFrameId("fr3_hand_tcp")].homogeneous.copy()
    snapshot = dict(q=arm,pose=vector(tcp),F_T_EE=np.linalg.inv(flange)@tcp,frame="fr3_link0",age=0.)
    return path,snapshot


def test_pinned_model_fk_and_deterministic_actual_joint_seeded_ik(real_model):
    path,snapshot = real_model
    v = Validator(snapshot, [-1,-1,-.5], [1,1,2], path)
    assert v.opening == pytest.approx(.08)
    assert v.f_t_tcp[2,3] == pytest.approx(.1034)
    pre = snapshot["pose"].copy(); pre[0] -= .02
    close = snapshot["pose"].copy(); close[2] += .01
    first = v.validate(.03,pre,close)
    second = v.validate(.03,pre,close)
    assert first == second
    assert first["pregrasp"]["position_error_m"] <= .005
    assert first["closure"]["position_error_m"] <= .005
    assert len(first["closure"]["q"]) == 7


def test_ik_accepts_original_five_mm_tolerance_at_actual_ee(real_model):
    path,snapshot = real_model
    v = Validator(snapshot, [-1,-1,-.5], [1,1,2], path)
    pose = snapshot["pose"].copy(); pose[0] += .004
    report = v.validate(.03,pose,pose)
    assert report["pregrasp"]["position_error_m"] == pytest.approx(.004)
    np.testing.assert_allclose(report["pregrasp"]["q"],snapshot["q"])


def test_pinned_model_refuses_inconsistent_actual_pose_and_unreachable_grasp(real_model):
    path,snapshot = real_model
    bad = dict(snapshot); bad["pose"] = snapshot["pose"].copy(); bad["pose"][0] += .1
    with pytest.raises(InvalidGrasp,match="mismatch"): Validator(bad,[-1,-1,-1],[1,1,2],path)
    v = Validator(snapshot,[-1,-1,-1],[1,1,2],path)
    with pytest.raises(InvalidGrasp,match="width"): v.validate(.09,snapshot["pose"],snapshot["pose"])
    outside = snapshot["pose"].copy(); outside[0]=3.
    with pytest.raises(InvalidGrasp,match="workspace"): v.validate(.03,outside,outside)
    unreachable = snapshot["pose"].copy(); unreachable[:3]=[.9,.9,1.9]
    with pytest.raises(InvalidGrasp,match="IK"): v.validate(.03,unreachable,unreachable)


def graspnet_row_at(v, q):
    """GraspNet center and rotation whose closing pose is the Hand TCP at joints q."""
    full = v.q.copy(); full[v._arm_indices] = q
    v.pin.framesForwardKinematics(v.model, v.data, full)
    tcp = v.data.oMf[v._frame_ids["fr3_hand_tcp"]].homogeneous
    rotation = np.column_stack((tcp[:3,2], tcp[:3,1], -tcp[:3,0]))
    return tcp[:3,3]+(CLOSE_BACKOFF_M-.02)*rotation[:,0], rotation


@pytest.mark.parametrize("joint7,half_turn,expected", [(3.02,True,3.02-np.pi), (-3.02,True,np.pi-3.02), (.7,False,.7)])
def test_half_turn_keeps_joint_seven_away_from_its_limits(real_model,joint7,half_turn,expected):
    path,snapshot = real_model
    v = Validator(snapshot, [-1,-1,-.5], [1,1,2], path)
    goal = np.array(snapshot["q"], float); goal[6] = joint7
    center,rotation = graspnet_row_at(v, goal)
    result = v(center, rotation, .03, .02)
    report = result["validation"]
    assert result["half_turn"] is half_turn
    assert report["closure"]["q"][6] == pytest.approx(expected, abs=.06)
    # The arm is redundant, so the other joints may settle slightly differently.
    np.testing.assert_allclose(report["closure"]["q"][:6], goal[:6], atol=.1)
    assert report["joint7_margin_rad"] > 1.4
    other = report["other_joint7_margin_rad"]
    assert other is None or other <= report["joint7_margin_rad"]
    # Same fingertip centre and approach; only the jaw axis may be reversed.
    tcp = matrix(result["close_pose_world"]) @ np.linalg.inv(v.f_t_ee) @ v.f_t_tcp
    np.testing.assert_allclose(tcp[:3,3], center+(.02-CLOSE_BACKOFF_M)*rotation[:,0], atol=1e-9)
    np.testing.assert_allclose(tcp[:3,2], rotation[:,0], atol=1e-9)
    np.testing.assert_allclose(tcp[:3,1], (-1 if half_turn else 1)*rotation[:,1], atol=1e-9)


def test_half_turn_does_not_rescue_an_unreachable_or_outside_grasp(real_model):
    from cups.grasp_selection import InvalidGraspError
    path,snapshot = real_model
    v = Validator(snapshot, [-1,-1,-.5], [1,1,2], path)
    with pytest.raises(InvalidGraspError,match="workspace"): v([3.,0,.3],np.eye(3),.03,.02)
    with pytest.raises(InvalidGraspError,match="IK"): v([.9,.9,1.8],np.eye(3),.03,.02)
    with pytest.raises(InvalidGraspError,match="width"): v([.4,0,.3],np.eye(3),.09,.02)


@pytest.mark.parametrize("can_pour", [(True, False), (False, True), (True, True), (False, False)])
def test_a_rating_replaces_joint_seven_travel_and_can_reject_a_half_turn(can_pour):
    from cups.grasp_selection import InvalidGraspError
    v = Validator.__new__(Validator)  # Only the choice between the two half turns is tested here.
    v.grasp_poses = lambda center, rotation, depth: (rotation, rotation)
    # The half turn has more joint 7 travel left, but a worse rating.
    v.validate = lambda width, pre, close: dict(
        closure=dict(q=[0.]*6+[close[0, 1]]))
    v._joint7_margin = lambda report: .5 if report["closure"]["q"][6] == 1. else 2.
    def rate(pose, joints):
        turned = int(joints[6] != 1.)
        if not can_pour[turned]:
            raise InvalidGrasp("cannot pour")
        return .2 if turned else .4
    v.rate = rate
    rotation = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    if not any(can_pour):
        with pytest.raises(InvalidGraspError, match="cannot pour"):
            v(np.zeros(3), rotation, .03, .02)
        return
    result = v(np.zeros(3), rotation, .03, .02)
    assert result["half_turn"] is (not can_pour[0])
    assert result["validation"]["rating"] == (.4 if can_pour[0] else .2)
