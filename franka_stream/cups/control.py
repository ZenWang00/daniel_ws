"""Hardware-independent adapter for the original, A-confirmed cup experiment.

The numerical controller and capture route are the upstream 7f1d398 baseline.
This adapter replaces simulation ticks/gripper truth with explicit observations.
Commands are descriptions only; this module never connects to a robot.
"""
from pathlib import Path
import sys
import time

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from ReKepLab.ReKep.cup_pair_control import CupPairControl
from ReKepLab.ReKep.grasp_capture import assess_capture


DEFAULT_STICK_SPEED = .03
BASELINE_STICK_SPEED = .14


def validate_stick_speed(value):
    speed = float(value)
    if not np.isfinite(speed) or not 0. < speed <= BASELINE_STICK_SPEED:
        raise ValueError('Stick target progression speed must be finite and in (0, 0.14] m/s')
    return speed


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
        self.retry_after = None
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
            raise ValueError("Retry must retain every original cup and its semantic weight")
        self.grasps = list(grasps)
        self.core = CupPairControl(
            [g["pregrasp_pose_world"] for g in grasps],
            [g["close_pose_world"] for g in grasps], self.weights, self.camera_right,
            approach_speed=self.stick_speed)

    def complete_retry(self, grasps, observation_time):
        """Install one attempt from a *post-opening* camera frame, keeping weights."""
        if self.phase != "waiting_for_vision":
            raise RuntimeError("A new attempt is only accepted after an empty grasp and opening")
        if (not np.isfinite(observation_time) or self.retry_after is None
                or observation_time <= self.retry_after):
            raise ValueError("Retry needs a camera frame captured after opening completed")
        old_ids = [g.get("keypoint_index") for g in self.grasps]
        if [g.get("keypoint_index") for g in grasps] != old_ids:
            raise ValueError("Retry changed the original selected keypoint IDs/order")
        self._make_core(grasps)
        self.phase = "approach"
        self.retry_after = None

    def _measure(self, measured):
        i = self.core.current_index
        if i is None:
            return dict(ready=False, distance_m=None, selected=None)
        distance, ready = assess_capture(measured, self.core.selected_pose)
        return dict(ready=ready, distance_m=distance, selected=i,
                    confidence=float(self.core.confidence[i]), capture_center="grasp",
                    capture_radius_m=.05)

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
        self.phase = "waiting_cancel" if cancel else "aborting_open"
        return self._result(measured, {"kind": "cancel"} if cancel else {"kind": "open", "width": .08},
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
            if status in ("cancelled", "succeeded", "rejected") or (status == "failed" and not feedback.get("error")):
                self.phase = "aborting_open"
                return self._result(self.hold_pose, {"kind": "open", "width": .08})
            if status in ("error", "timeout", "failed"):
                self.phase = "fault"
                self.last_error = feedback.get("error") or "Gripper cancellation unconfirmed"
            return self._result(self.hold_pose)
        if self.phase in ("closing", "opening", "aborting_open"):
            if status == "pending":
                return self._result(self.hold_pose)
            if status == "succeeded":
                if self.phase == "closing":
                    self.phase = "held_unverified"
                    return self._result(self.hold_pose, event="gripper_reported_grasp_identity_unverified")
                if self.phase == "aborting_open":
                    self.phase = "approach"
                    return self._result(self.hold_pose)
                self.phase = "waiting_for_vision"
                self.retry_after = self.clock()
                return self._result(self.hold_pose, event="retry_needs_fresh_observation")
            # Only a definitive unsuccessful grasp, without a device/transport
            # error, follows the original empty-grasp retry. Other outcomes stop.
            if self.phase == "closing" and status == "failed" and not feedback.get("error"):
                self.phase = "opening"
                return self._result(self.hold_pose, {"kind": "open", "width": .08}, event="empty_grasp")
            self.phase = "fault"
            self.last_error = feedback.get("error") or f"Gripper action {status}"
            return self._result(self.hold_pose)
        if self.phase in ("held_unverified", "success", "wrong_object", "fault", "waiting_for_vision"):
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
            self.core.begin_capture(measured, self.core.current_index)
            self.phase = "advancing"
            self._advance_steps = 0
            self._stage_started = self.clock()
        previous = self.core.capture_route.stage
        target, reached = self.core.advance_to_grasp(measured, self.period)
        if reached:
            self.hold_pose = target.copy()
            self.phase = "closing"
            grasp = self.grasps[self.core.locked_index]
            return self._result(target, {"kind": "grasp", "width": float(grasp["width_m"]), "force": 20.},
                                event="grasp_pose_reached")
        if self.core.capture_route.stage != previous:
            self._advance_steps = 0
            self._stage_started = self.clock()
        self._advance_steps += 1
        # The original gives each stage eight enabled simulation seconds. On
        # hardware use elapsed monotonic time; a slower GUI/control loop must
        # not silently lengthen that deadline. Numerical controller dt is fixed.
        if self.clock() - self._stage_started >= 8.:
            return self._abort(measured, "approach_timeout", cancel=False)
        return self._result(target)
