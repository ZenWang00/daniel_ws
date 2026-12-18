"""World-frame capture gate and measured pregrasp motion for operator-confirmed grasps."""

import numpy as np
from scipy.spatial.transform import Rotation


CAPTURE_RADIUS_M = 0.05
ANGLE_TOLERANCE_RAD = np.deg2rad(3.)
TURN_SPEED_RAD_S = 1.2


def assess_capture(tcp_pose, grasp_pose):
    """Return world-frame distance in metres and whether A can commit this target."""
    displacement = np.asarray(tcp_pose, dtype=float)[:3] - np.asarray(grasp_pose, dtype=float)[:3]
    distance = float(np.linalg.norm(displacement))
    return distance, bool(distance <= CAPTURE_RADIUS_M)


class CaptureRoute:
    """Freeze the A-edge TCP, pregrasp and grasp for the duration of one attempt."""

    stages = ("x", "y", "z", "align", "approach", "done")

    def __init__(self, start, pregrasp, grasp):
        poses = np.array([start, pregrasp, grasp], dtype=float)
        if poses.shape != (3, 7) or not np.isfinite(poses).all():
            raise ValueError("Expected three finite world poses in xyz, xyzw order")
        poses[:, 3:] = Rotation.from_quat(poses[:, 3:]).as_quat()
        start, self.pregrasp, self.grasp = poses

        pose = start.copy()
        waypoints = [pose.copy()]
        for axis in range(3):
            pose[axis] = self.pregrasp[axis]
            waypoints.append(pose.copy())
        pose[3:] = self.grasp[3:]
        waypoints.extend((pose, self.grasp.copy()))
        self.waypoints = np.array(waypoints)
        self._start_rotation = Rotation.from_quat(start[3:])
        self._grasp_rotation = Rotation.from_quat(self.grasp[3:])
        self._turn = (self._start_rotation.inv() * self._grasp_rotation).as_rotvec()
        self._stage_index = 0
        self._progress = 0.
        self._command = start.copy()

    @property
    def stage(self):
        return self.stages[self._stage_index]

    def summary(self):
        return dict(stages=list(self.stages[:-1]), waypoints=self.waypoints.tolist())

    def advance(self, measured, dt, speed, position_tolerance=.005):
        """Return the next command and whether the measured TCP has finished the route."""
        measured = np.asarray(measured, dtype=float)
        if not np.isfinite([dt, speed, position_tolerance]).all() or min(dt, speed, position_tolerance) <= 0.:
            raise ValueError("Capture period, speed and tolerance must be positive")
        if measured.shape != (7,) or not np.isfinite(measured).all():
            raise ValueError("Expected a finite measured TCP pose")
        rotation = Rotation.from_quat(measured[3:])
        while self.stage != "done":
            start, end = self.waypoints[self._stage_index:self._stage_index + 2]
            at_position = np.linalg.norm(measured[:3] - end[:3]) <= position_tolerance
            needs_angle = self.stage in ("align", "approach")
            aligned = not needs_angle or (rotation.inv() * self._grasp_rotation).magnitude() <= ANGLE_TOLERANCE_RAD
            if at_position and aligned:
                # Issue an exact endpoint once before changing axes, even for a
                # sub-tolerance residual. Coincident waypoints cost no control tick.
                if not np.array_equal(self._command, end):
                    self._command = end.copy()
                    return self._command.copy(), False
                self._stage_index += 1
                self._progress = 0.
                continue

            self._command = start.copy()
            if self.stage == "align":
                angle = np.linalg.norm(self._turn)
                if angle > 1e-12:
                    self._progress = min(angle, self._progress + TURN_SPEED_RAD_S * dt)
                    turn = Rotation.from_rotvec(self._turn * (self._progress / angle))
                    self._command[3:] = (self._start_rotation * turn).as_quat()
            else:
                delta = end[:3] - start[:3]
                length = np.linalg.norm(delta)
                if length > 1e-12:
                    direction = delta / length
                    travelled = np.clip((measured[:3] - start[:3]) @ direction, 0., length)
                    next_progress = min(length, self._progress + speed * dt, travelled + .015)
                    self._progress = max(self._progress, next_progress)
                    self._command[:3] += self._progress * direction
            return self._command.copy(), False
        # A caller may still be waiting for contact after the route has finished.
        at_grasp = np.linalg.norm(measured[:3] - self.grasp[:3]) <= position_tolerance
        aligned = (rotation.inv() * self._grasp_rotation).magnitude() <= ANGLE_TOLERANCE_RAD
        return self.grasp.copy(), bool(at_grasp and aligned)
