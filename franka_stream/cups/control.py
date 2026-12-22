"""Hardware-independent adapter for the original, A-confirmed cup experiment.

The numerical controller and capture route are the upstream 7f1d398 baseline.
This adapter replaces simulation ticks/gripper truth with explicit observations.
Commands are descriptions only; this module never connects to a robot.
"""
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from ReKepLab.ReKep.cup_pair_control import CupPairControl
from ReKepLab.ReKep.goal_belief import GoalBelief
from ReKepLab.ReKep.grasp_capture import ANGLE_TOLERANCE_RAD, CaptureRoute, assess_capture


DEFAULT_STICK_SPEED = .01
BASELINE_STICK_SPEED = .14
# Translation after A. The simulation baseline default is .04 m/s.
CAPTURE_SPEED = .01
# Turning after A, at the pregrasp position. The baseline turns at 1.2 rad/s.
CAPTURE_TURN_SPEED = .3
# The command may lead the measured TCP by at most this much (baseline value).
CAPTURE_LEAD_M = .015
# A is accepted within this distance of the grasp pose. The baseline uses .05 m.
CAPTURE_RADIUS_M = .10
# Close until contact. GraspNet's width includes clearance, so a hand sent to that
# width can stop before it presses on the object. The baseline force is 20 N.
GRIP_TARGET_WIDTH_M = .005
GRIP_FORCE_N = 40.
MIN_STAGE_TIMEOUT_S = 8.
STAGE_TIMEOUT_MARGIN_S = 5.


def validate_stick_speed(value):
    speed = float(value)
    if not np.isfinite(speed) or not 0. < speed <= BASELINE_STICK_SPEED:
        raise ValueError('Stick target progression speed must be finite and in (0, 0.14] m/s')
    return speed


class SteadyCaptureRoute(CaptureRoute):
    """The baseline route and tolerances, with every part commanded at a set speed.

    The baseline sends the endpoint of a stage as soon as the measured TCP is
    within tolerance, so the arm covers the last 5 mm in one jump. Here a stage
    ends only after its command has reached the endpoint at the set speed and the
    measured TCP is within the same tolerance.
    """

    def advance(self, measured, dt, speed, position_tolerance=.005):
        """Return the next command and whether the measured TCP has finished the route."""
        measured = np.asarray(measured, dtype=float)
        if not np.isfinite([dt, speed, position_tolerance]).all() or min(dt, speed, position_tolerance) <= 0.:
            raise ValueError("Capture period, speed and tolerance must be positive")
        if measured.shape != (7,) or not np.isfinite(measured).all():
            raise ValueError("Expected a finite measured TCP pose")
        misaligned = (Rotation.from_quat(measured[3:]).inv() * self._grasp_rotation).magnitude()
        aligned = misaligned <= ANGLE_TOLERANCE_RAD
        while self.stage != "done":
            start, end = self.waypoints[self._stage_index:self._stage_index + 2]
            turning = self.stage == "align"
            delta = end[:3] - start[:3]
            total = float(np.linalg.norm(self._turn if turning else delta))
            if total <= 1e-9:
                self._progress = total
            if self._progress >= total:
                at_position = np.linalg.norm(measured[:3] - end[:3]) <= position_tolerance
                if at_position and (aligned or self.stage not in ("align", "approach")):
                    self._stage_index += 1
                    self._progress = 0.
                    continue
                self._command = end.copy()
                return self._command.copy(), False
            if turning:
                self._progress = min(total, self._progress + CAPTURE_TURN_SPEED * dt)
            else:
                travelled = np.clip((measured[:3] - start[:3]) @ delta / total, 0., total)
                self._progress = max(self._progress, min(total, self._progress + speed * dt,
                                                         travelled + CAPTURE_LEAD_M))
            if self._progress >= total:
                self._command = end.copy()
            else:
                self._command = start.copy()
                fraction = self._progress / total
                if turning:
                    self._command[3:] = (self._start_rotation *
                                         Rotation.from_rotvec(self._turn * fraction)).as_quat()
                else:
                    self._command[:3] += fraction * delta
            return self._command.copy(), False
        at_grasp = np.linalg.norm(measured[:3] - self.grasp[:3]) <= position_tolerance
        return self.grasp.copy(), bool(at_grasp and aligned)


class GoalBeliefCupControl(CupPairControl):
    """The upstream approach motion with targets scored by Eq. (2) of the paper.

    Travel is measured from the TCP plus this tick's command, so a lagging arm
    cannot build up a fictitious position. Released sticks freeze the belief.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.goal_belief = GoalBelief(self.weights)
        self._commanded_move = None

    def step(self, u, measured_ee_pose, dt):
        stick, start = np.asarray(u, dtype=float), np.asarray(measured_ee_pose, dtype=float)[:2]
        move = self.table_mapping @ (stick / max(1., np.linalg.norm(stick))) * self.approach_speed * dt
        self._commanded_move = (start, start + move)
        return super().step(u, measured_ee_pose, dt)

    def _confidence_update(self, next_distances):
        self.confidence = self.goal_belief.update(*self._commanded_move, self.close[:, :2])
        best = int(self.confidence.argmax())
        if (self.current_index is None or
                self.confidence[best] - self.confidence[self.current_index] > self.switch_margin):
            self.current_index = best


class Controller:
    def __init__(self, grasps, weights, camera_right, period=.02, *, clock=time.monotonic,
                 ensure_open=False, stick_speed=DEFAULT_STICK_SPEED):
        self.weights = np.asarray(weights, dtype=float).copy()
        self.camera_right = np.asarray(camera_right, dtype=float).copy()
        self.period = float(period)
        if not np.isfinite(period) or period <= 0:
            raise ValueError("Control period must be positive")
        self.clock = clock
        self.stick_speed = validate_stick_speed(stick_speed)
        self.phase = "approach"
        self.capture_state = None
        self.last_error = None
        self.hold_pose = None
        self._initial_pose = None
        self._initialized = False
        self._a_down = False
        self._advance_steps = 0
        self._stage_started = None
        self._needs_open = bool(ensure_open)
        self._initial_rearm = False
        self._make_core(grasps)

    def _make_core(self, grasps):
        if len(grasps) != len(self.weights):
            raise ValueError("Every grasp must have one semantic weight")
        self.grasps = list(grasps)
        self.core = GoalBeliefCupControl(
            [g["pregrasp_pose_world"] for g in grasps],
            [g["close_pose_world"] for g in grasps], self.weights, self.camera_right,
            approach_speed=self.stick_speed, capture_speed=CAPTURE_SPEED)

    def _stage_timeout(self):
        """Commanded travel time of the current capture stage plus a stall margin."""
        route = self.core.capture_route
        index = min(route.stages.index(route.stage), len(route.waypoints)-2)
        start, end = route.waypoints[index:index + 2]
        length = np.linalg.norm(end[:3] - start[:3])
        angle = (Rotation.from_quat(start[3:]).inv() * Rotation.from_quat(end[3:])).magnitude()
        travel = max(length / self.core.capture_speed, angle / CAPTURE_TURN_SPEED)
        return max(MIN_STAGE_TIMEOUT_S, travel + STAGE_TIMEOUT_MARGIN_S)

    def _measure(self, measured):
        i = self.core.current_index
        if i is None:
            return dict(ready=False, distance_m=None, selected=None)
        distance, _ = assess_capture(measured, self.core.selected_pose)
        return dict(ready=distance <= CAPTURE_RADIUS_M, distance_m=distance, selected=i,
                    confidence=float(self.core.confidence[i]), capture_center="grasp",
                    capture_radius_m=CAPTURE_RADIUS_M)

    def _result(self, pose, gripper=None, *, event=None):
        return dict(pose=np.asarray(pose, dtype=float).copy(), gripper=gripper,
                    phase=self.phase, selected=self.core.current_index,
                    locked=self.core.locked_index, confidence=self.core.confidence.copy(),
                    capture_state=self.capture_state, event=event, error=self.last_error)

    def _abort(self, measured, reason, *, cancel):
        self.last_error = reason
        self.hold_pose = measured.copy()
        self.core.cancel_capture()
        self._advance_steps = 0
        self._stage_started = None
        self.phase = "waiting_cancel" if cancel else "capture_stopped"
        return self._result(measured, {"kind": "cancel"} if cancel else None,
                            event="capture_aborted")

    def step(self, stick, a_pressed, enabled, snapshot, gripper_feedback=None):
        """Consume a fresh snapshot and input; return one pose plus optional action.

        ``a_pressed`` is an edge from the input adapter. Consecutive True values
        are additionally suppressed. Gripper commands occur once on transitions;
        the caller retains/polls their action handle and supplies terminal status.
        ``enabled`` means the input has synchronized and centered, not that LB
        is held. A reset still interrupts an in-progress action.
        """
        measured = np.asarray(snapshot["pose"], dtype=float)
        if measured.shape != (7,) or not np.isfinite(measured).all():
            raise ValueError("Expected finite measured EE xyz/xyzw")
        u = np.asarray(stick, dtype=float)
        if u.shape != (2,) or not np.isfinite(u).all():
            raise ValueError("Expected two finite right/forward joystick components")
        edge = bool(a_pressed and not self._a_down)
        self._a_down = bool(a_pressed)
        if not self._initialized:
            self._initial_pose = measured.copy()
            self.hold_pose = measured.copy()
            self.core.step((0., 0.), measured, self.period)
            self._initialized = True
        self.capture_state = self._measure(measured)
        feedback = gripper_feedback or {"status": "pending"}
        status = feedback.get("status", "pending")

        if self.phase == "initial_opening":
            if not enabled:
                self.hold_pose = measured.copy()
                self.phase = "initial_cancelling"
                return self._result(self.hold_pose, {"kind": "cancel"})
            if status == "succeeded":
                self._needs_open = False
                self._initial_pose = measured.copy()
                self.phase = "approach"
                return self._result(self.hold_pose)
            if status != "pending":
                self.phase = "fault"
                self.last_error = feedback.get("error") or f"Initial gripper opening {status}"
            return self._result(self.hold_pose)
        if self.phase == "initial_cancelling":
            if status in ("cancelled", "succeeded", "rejected") or (status == "failed" and not feedback.get("error")):
                self.phase = "approach"
                self._initial_rearm = True
                return self._result(measured)
            if status in ("timeout", "error", "failed"):
                self.phase = "fault"
                self.last_error = feedback.get("error") or "Initial opening cancellation unconfirmed"
            return self._result(self.hold_pose)
        if self.phase == "approach" and self._needs_open:
            if not enabled:
                return self._result(measured)
            if self._initial_rearm:
                # After cancellation, center once before a new user command;
                # no LB release/press cycle is part of this experiment.
                if not np.any(u) and not edge:
                    self._initial_rearm = False
                return self._result(measured)
            # Input readiness alone must not open the hand as initialization
            # finishes. Wait for an intentional stick movement or a fresh A.
            if not np.any(u) and not edge:
                return self._result(measured)
            width, age = snapshot.get("width"), snapshot.get("width_age", float("inf"))
            if width is None or not np.isfinite([width, age]).all() or age > .5 or not 0 <= width <= .081:
                self.phase = "fault"
                self.hold_pose = measured.copy()
                self.last_error = "Fresh measured gripper width required before initial motion"
                return self._result(measured)
            self._initial_pose = measured.copy()
            self.hold_pose = measured.copy()
            if width < .079:
                self.phase = "initial_opening"
                return self._result(measured, {"kind": "open", "width": .08})
            self._needs_open = False

        if self.phase in ("advancing", "closing") and not enabled:
            return self._abort(measured, "input_not_ready", cancel=self.phase == "closing")
        if self.phase == "waiting_cancel":
            if status == "succeeded" and not feedback.get("error"):
                self.phase = "grasp_complete"
                self.last_error = None
                return self._result(self.hold_pose, event="gripper_action_finished_manual_verification")
            if status in ("cancelled", "rejected") or (status == "failed" and not feedback.get("error")):
                self.phase = "capture_stopped"
                return self._result(self.hold_pose, event="capture_stopped")
            if status in ("error", "timeout", "failed", "succeeded"):
                self.phase = "fault"
                self.last_error = feedback.get("error") or "Gripper cancellation unconfirmed"
            return self._result(self.hold_pose)
        if self.phase == "closing":
            if status == "pending":
                return self._result(self.hold_pose)
            if status in ("succeeded", "failed") and not feedback.get("error"):
                # A terminal command result does not establish whether an
                # object is held. The operator judges; never release or retry.
                self.phase = "grasp_complete"
                return self._result(self.hold_pose, event="gripper_action_finished_manual_verification")
            self.phase = "fault"
            self.last_error = feedback.get("error") or f"Gripper action {status}"
            return self._result(self.hold_pose)
        if self.phase in ("grasp_complete", "capture_stopped", "fault"):
            return self._result(self.hold_pose)
        if self.phase == "approach":
            pose, _ = self.core.step(u if enabled else (0., 0.), measured, self.period)
            self.capture_state = self._measure(measured)
            if self._initial_pose is not None:
                if not edge and not np.any(u):
                    return self._result(self._initial_pose)
                self._initial_pose = None
            if not edge:
                return self._result(pose)
            if not enabled or not self.capture_state["ready"]:
                self.last_error = "input_not_ready" if not enabled else "outside_capture_sphere"
                return self._result(pose, event="capture_rejected")
            self.last_error = None
            index = self.core.current_index
            self.core.begin_capture(measured, index)
            self.core.capture_route = SteadyCaptureRoute(measured, self.core.pre[index], self.core.close[index])
            self.phase = "advancing"
            self._advance_steps = 0
            self._stage_started = self.clock()
        previous = self.core.capture_route.stage
        target, reached = self.core.advance_to_grasp(measured, self.period)
        if reached:
            self.hold_pose = target.copy()
            self.phase = "closing"
            return self._result(target, {"kind": "grasp", "width": GRIP_TARGET_WIDTH_M, "force": GRIP_FORCE_N},
                                event="grasp_pose_reached")
        if self.core.capture_route.stage != previous:
            self._advance_steps = 0
            self._stage_started = self.clock()
        self._advance_steps += 1
        # The original gives each stage eight enabled simulation seconds. A long
        # stage at the hardware speed needs more than that by itself. Use elapsed
        # monotonic time; a slower GUI/control loop must not silently lengthen
        # the deadline. Numerical controller dt is fixed.
        if self.clock() - self._stage_started >= self._stage_timeout():
            return self._abort(measured, "approach_timeout", cancel=False)
        return self._result(target)
