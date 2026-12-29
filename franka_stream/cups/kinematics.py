"""FR3 + Franka Hand endpoint feasibility using the pinned robot description.

GraspNet's x axis is approach and y axis is jaw separation. The Hand TCP uses
z for approach and y for separation. The configured, measured F_T_EE is applied
after deriving flange targets, so a custom EE frame is never assumed to be TCP.
"""
from pathlib import Path
import os
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation


# Observed on the real robot: for every grasp, the hand ends about this far too
# deep along the approach. The closing pose stops short by it; the pregrasp stays.
CLOSE_BACKOFF_M = .02


class InvalidGrasp(ValueError):
    pass


def matrix(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape == (4, 4):
        result = pose.copy()
    elif pose.shape == (7,):
        result = np.eye(4)
        result[:3, 3] = pose[:3]
        result[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    else:
        raise InvalidGrasp("Expected pose xyz/xyzw or a 4x4 transform")
    if (not np.isfinite(result).all() or not np.allclose(result[3], [0, 0, 0, 1])
            or not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(result[:3, :3]) < .999):
        raise InvalidGrasp("Invalid rigid transform")
    return result


def vector(transform):
    transform = matrix(transform)
    return np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()]


def hand_grasp_poses(center, rotation, depth, flange_to_tcp, flange_to_ee, pregrasp_distance=.07,
                     close_backoff=CLOSE_BACKOFF_M):
    center, rotation = np.asarray(center, dtype=float), np.asarray(rotation, dtype=float)
    if (center.shape != (3,) or rotation.shape != (3, 3)
            or not np.isfinite([depth, pregrasp_distance]).all() or depth <= 0
            or not 0 <= close_backoff < pregrasp_distance):
        raise InvalidGrasp("Invalid GraspNet center, rotation, depth, pregrasp distance or close backoff")
    desired_tcp = np.eye(4)
    desired_tcp[:3, :3] = np.column_stack((-rotation[:, 2], rotation[:, 1], rotation[:, 0]))
    grasp_tcp = center + depth * rotation[:, 0]
    desired_tcp[:3, 3] = grasp_tcp - close_backoff * rotation[:, 0]
    desired_tcp = matrix(desired_tcp)
    tcp_to_ee = np.linalg.inv(matrix(flange_to_tcp)) @ matrix(flange_to_ee)
    close = desired_tcp @ tcp_to_ee
    desired_tcp[:3, 3] = grasp_tcp - pregrasp_distance * rotation[:, 0]
    return vector(desired_tcp @ tcp_to_ee), vector(close)


class Validator:
    # Optional: maps a feasible hand pose and its joints to a score, or raises InvalidGrasp.
    rate = None

    def __init__(self, snapshot, bounds_min, bounds_max, urdf=None):
        import pinocchio as pin
        self.pin = pin
        path = Path(urdf or os.environ.get("DANIEL_CUPS_URDF", "/opt/daniel/fr3_hand.urdf"))
        if not path.is_file():
            raise InvalidGrasp(f"Pinned FR3 Hand URDF missing: {path}; rebuild the runtime image")
        self.urdf = path.resolve()
        self.urdf_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.model = pin.buildModelFromUrdf(str(path))
        self.data = self.model.createData()
        self._frame_ids = {}
        for name in ("fr3_link0", "fr3_link8", "fr3_hand", "fr3_hand_tcp", "fr3_leftfinger", "fr3_rightfinger"):
            index = self.model.getFrameId(name)
            if index >= self.model.nframes:
                raise InvalidGrasp(f"FR3 Hand frame missing from pinned URDF: {name}")
            self._frame_ids[name] = index
        self._arm_indices = []
        self._arm_velocity_indices = []
        for name in (f"fr3_joint{i}" for i in range(1, 8)):
            index = self.model.getJointId(name)
            if not index or self.model.joints[index].nq != 1:
                raise InvalidGrasp(f"FR3 arm joint missing: {name}")
            self._arm_indices.append(self.model.joints[index].idx_q)
            self._arm_velocity_indices.append(self.model.joints[index].idx_v)
        self._finger_indices = []
        self.opening = 0.
        for name in ("fr3_finger_joint1", "fr3_finger_joint2"):
            index = self.model.getJointId(name)
            if not index or self.model.joints[index].nq != 1:
                raise InvalidGrasp(f"Franka Hand finger joint missing: {name}")
            qi = self.model.joints[index].idx_q
            self._finger_indices.append(qi)
            self.opening += float(self.model.upperPositionLimit[qi])
        if not .07 <= self.opening <= .081:
            raise InvalidGrasp("URDF does not describe the expected Franka Hand jaw limits")
        self.bounds_min, self.bounds_max = np.asarray(bounds_min, float), np.asarray(bounds_max, float)
        if (self.bounds_min.shape != (3,) or self.bounds_max.shape != (3,)
                or not np.isfinite([self.bounds_min, self.bounds_max]).all()
                or np.any(self.bounds_min >= self.bounds_max)):
            raise InvalidGrasp("Invalid base-frame workspace bounds")
        self.update_snapshot(snapshot)

    def update_snapshot(self, snapshot):
        if snapshot.get("frame") not in ("fr3_link0", "base"):
            raise InvalidGrasp("Kinematics require the measured Franka base frame")
        if snapshot.get("age", float("inf")) > .2:
            raise InvalidGrasp("Measured robot state is stale")
        self.f_t_ee = matrix(snapshot["F_T_EE"])
        arm_q = np.asarray(snapshot["q"], float)
        if arm_q.shape != (7,) or not np.isfinite(arm_q).all():
            raise InvalidGrasp("Seven actual measured arm joints are required")
        self.q = self.pin.neutral(self.model)
        self.q[self._arm_indices] = arm_q
        self.q[self._finger_indices] = self.opening / 2.
        if np.any(self.q < self.model.lowerPositionLimit) or np.any(self.q > self.model.upperPositionLimit):
            raise InvalidGrasp("Actual joint state lies outside pinned model limits")
        self.pin.framesForwardKinematics(self.model, self.data, self.q)
        base = self.data.oMf[self._frame_ids["fr3_link0"]].homogeneous.copy()
        flange = np.linalg.inv(base) @ self.data.oMf[self._frame_ids["fr3_link8"]].homogeneous
        tcp = np.linalg.inv(base) @ self.data.oMf[self._frame_ids["fr3_hand_tcp"]].homogeneous
        self.f_t_tcp = np.linalg.inv(flange) @ tcp
        predicted = flange @ self.f_t_ee
        observed = matrix(snapshot["pose"])
        position_error = np.linalg.norm(predicted[:3, 3] - observed[:3, 3])
        angle_error = Rotation.from_matrix(predicted[:3, :3].T @ observed[:3, :3]).magnitude()
        if position_error > .01 or angle_error > np.deg2rad(3.):
            raise InvalidGrasp(f"Pinned model/actual F_T_EE mismatch: {position_error:.4f} m, {np.degrees(angle_error):.2f} deg")
        self.fk_errors = {"position_m": float(position_error), "angle_rad": float(angle_error)}
        self._root_to_base = base

    def grasp_poses(self, center, rotation, depth, pregrasp_distance=.07):
        return hand_grasp_poses(center, rotation, depth, self.f_t_tcp, self.f_t_ee, pregrasp_distance)

    def _solve(self, desired_ee, seed):
        pin = self.pin
        desired_ee = matrix(desired_ee)
        p = desired_ee[:3, 3]
        if np.any(p < self.bounds_min) or np.any(p > self.bounds_max):
            raise InvalidGrasp(f"Grasp EE pose outside base workspace: {p.tolist()}")
        desired = self._root_to_base @ desired_ee @ np.linalg.inv(self.f_t_ee)
        goal = pin.SE3(desired[:3, :3], desired[:3, 3])
        q = seed.copy()
        frame = self._frame_ids["fr3_link8"]
        position_error = angle_error = float("inf")
        for _ in range(240):
            pin.framesForwardKinematics(self.model, self.data, q)
            current = self.data.oMf[frame]
            difference = current.actInv(goal)
            error = pin.log6(difference).vector
            # Original Fetch acceptance is 5 mm / 3 degrees at the commanded EE,
            # not at the flange; the actual tool offset can couple rotation and
            # EE translation errors even when the flange position is close.
            current_ee = np.linalg.inv(self._root_to_base) @ current.homogeneous @ self.f_t_ee
            position_error = np.linalg.norm(current_ee[:3, 3] - desired_ee[:3, 3])
            angle_error = np.linalg.norm(error[3:])
            if position_error <= .005 and angle_error <= np.deg2rad(3.):
                return q, {"position_error_m": float(position_error), "angle_error_rad": float(angle_error),
                           "q": q[self._arm_indices].tolist()}
            jac = pin.computeFrameJacobian(self.model, self.data, q, frame, pin.ReferenceFrame.LOCAL)
            jac = jac[:, self._arm_velocity_indices]
            # log-Jacobian correction is important away from the target frame.
            jac = pin.Jlog6(difference.inverse()) @ jac
            velocity = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
            velocity *= min(1., .15 / max(np.linalg.norm(velocity), 1e-12))
            tangent = np.zeros(self.model.nv)
            tangent[self._arm_velocity_indices] = velocity
            q = pin.integrate(self.model, q, tangent)
            q[self._arm_indices] = np.clip(q[self._arm_indices],
                self.model.lowerPositionLimit[self._arm_indices] + 1e-5,
                self.model.upperPositionLimit[self._arm_indices] - 1e-5)
        raise InvalidGrasp(f"No deterministic IK from measured joints: error={position_error:.4f} m/{np.degrees(angle_error):.2f} deg")

    def validate(self, width, pre, close):
        if not np.isfinite(width) or not 0 < width <= self.opening:
            raise InvalidGrasp(f"Grasp width {width} does not fit the actual Hand")
        q, pre_report = self._solve(pre, self.q)
        _, close_report = self._solve(close, q)
        return {"pregrasp": pre_report, "closure": close_report, "franka_open_gap_m": self.opening,
                "F_T_EE": self.f_t_ee.tolist(), "F_T_TCP": self.f_t_tcp.tolist(),
                "urdf_sha256": self.urdf_sha256, "fk_crosscheck": self.fk_errors,
                "close_backoff_m": CLOSE_BACKOFF_M}

    def candidate(self, row, keypoint=None):
        """Validate one base-frame GraspNet row; caller retains the original ranking."""
        row = np.asarray(row, float)
        if row.shape != (17,) or not np.isfinite(row).all():
            raise InvalidGrasp("Expected a finite 17-column GraspNet row in robot base")
        rotation, center = row[4:13].reshape(3, 3), row[13:16]
        pre, close = self.grasp_poses(center, rotation, row[3])
        report = self.validate(row[1], pre, close)
        result = dict(center_world=center.tolist(), rotation_world=rotation.tolist(), approach_world=rotation[:, 0].tolist(),
                      width_m=float(row[1]), depth_m=float(row[3]), score=float(row[0]),
                      pregrasp_pose_world=pre.tolist(), close_pose_world=close.tolist(), validation=report)
        if keypoint is not None:
            result["distance_m"] = float(np.linalg.norm(center - np.asarray(keypoint)))
        return result

    def _joint7_margin(self, report):
        """Smallest distance of joint 7 to its limits over the two checked poses."""
        index = self._arm_indices[6]
        lower, upper = self.model.lowerPositionLimit[index], self.model.upperPositionLimit[index]
        angles = [report[label]["q"][6] for label in ("pregrasp", "closure")]
        return float(min(min(q-lower, upper-q) for q in angles))

    def __call__(self, center_base, rotation_base, width_m, depth_m):
        """Check the grasp and its half turn; keep the better rated one, by default for joint 7 travel left.

        Exchanging the two identical fingers is the same grasp. It moves joint 7 by
        half a turn and leaves the other joints alone, so whenever one version sits
        near a joint 7 limit the other sits near the middle of its range.
        """
        from .grasp_selection import HALF_TURN, InvalidGraspError
        options, errors = [], []
        for half_turn in (False, True):
            rotation = np.asarray(rotation_base) @ HALF_TURN if half_turn else rotation_base
            try:
                pre, close = self.grasp_poses(center_base, rotation, depth_m)
                report = self.validate(width_m, pre, close)
                if self.rate is not None:
                    report = dict(report, rating=self.rate(close, report["closure"]["q"]))
            except InvalidGrasp as exc:
                errors.append(exc)
                continue
            options.append(dict(pregrasp_pose_world=pre.tolist(), close_pose_world=close.tolist(),
                                half_turn=half_turn, validation=dict(report, joint7_margin_rad=self._joint7_margin(report))))
        if not options:
            reasons = list(dict.fromkeys(map(str, errors)))
            raise InvalidGraspError("; half turn: ".join(reasons)) from errors[0]
        best = max(options, key=lambda option: option["validation"].get(
            "rating", option["validation"]["joint7_margin_rad"]))
        best["validation"]["other_joint7_margin_rad"] = next(
            (option["validation"]["joint7_margin_rad"] for option in options if option is not best), None)
        return best
