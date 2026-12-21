"""ROS 2 Franka client with tracked, cancellable gripper actions.

Preview constructs subscriptions only. No target publisher or action client is
created until explicitly requested with ``live=True``.
"""
from dataclasses import dataclass
from copy import deepcopy
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation


def pose_array(stamped):
    p = stamped.pose.position
    q = stamped.pose.orientation
    result = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=float)
    if not np.isfinite(result).all() or np.linalg.norm(result[3:]) < 1e-8:
        raise ValueError("Invalid robot pose")
    result[3:] /= np.linalg.norm(result[3:])
    return result


def pose_matrix(pose):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


class RobotStateError(RuntimeError):
    """A failed motion gate with the exact sample used to reject the command."""

    def __init__(self, state, reasons):
        self.robot_snapshot = deepcopy(state)
        self.reasons = tuple(reasons)
        super().__init__(
            "Robot state is stale or the controller is not ready: "
            f"reasons={','.join(self.reasons)}; state_age_s={state['age']!r}; "
            f"robot_mode={state['robot_mode']}; robot_errors={state['errors']!r}")


class ControllerStatusError(RuntimeError):
    """A controller-manager failure, distinct from a physical robot fault."""

    def __init__(self, message, state=None):
        self.controller_error = str(message)
        self.robot_snapshot = deepcopy(state)
        super().__init__(self.controller_error)


def check_robot_state(state):
    """Apply the existing motion gate without querying or changing the robot."""
    reasons = []
    if state['age'] > .2:
        reasons.append('state_stale')
    if state['errors']:
        reasons.append('robot_errors')
    if state['robot_mode'] not in (1, 2):
        reasons.append('mode_not_ready')
    if reasons:
        raise RobotStateError(state, reasons)


def _diagnostic_joint_velocity(joints):
    """Optional velocities in fr3_joint1..7 order; never gate on telemetry."""
    try:
        velocity = np.asarray(joints.velocity, dtype=float)
        names = list(joints.name)
        expected = [f'fr3_joint{i}' for i in range(1, 8)]
        if names:
            if not set(expected).issubset(names):
                return None
            velocity = velocity[[names.index(name) for name in expected]]
        if velocity.shape == (7,) and np.isfinite(velocity).all():
            return velocity.copy()
    except (AttributeError, TypeError, ValueError, IndexError):
        pass
    return None


def _optional_state_diagnostics(msg):
    """Read extra evidence from the same message without making it mandatory."""
    result = dict(dq=_diagnostic_joint_velocity(getattr(msg, 'measured_joint_state', None)),
                  dq_d=_diagnostic_joint_velocity(getattr(msg, 'desired_joint_state', None)),
                  last_motion_errors=None, control_command_success_rate=None,
                  source_stamp=None, robot_time=None)
    try:
        errors = msg.last_motion_errors
        result['last_motion_errors'] = [name for name in errors.get_fields_and_field_types()
                                        if bool(getattr(errors, name))]
    except (AttributeError, TypeError, ValueError):
        pass
    for source, target in [('control_command_success_rate', 'control_command_success_rate'),
                           ('time', 'robot_time')]:
        try:
            value = float(getattr(msg, source))
            if np.isfinite(value):
                result[target] = value
        except (AttributeError, TypeError, ValueError):
            pass
    try:
        stamp = msg.header.stamp
        result['source_stamp'] = dict(sec=int(stamp.sec), nanosec=int(stamp.nanosec))
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass
    return result


@dataclass
class GripperHandle:
    kind: str
    sent_at: float
    send_future: object
    goal: object = None
    result_future: object = None
    cancel_future: object = None
    cancel_requested: bool = False
    cancel_at: float = None
    terminal: dict = None


class Robot:
    def __init__(self, live=False, *, timeout=10., clock=time.monotonic):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from franka_msgs.msg import FrankaRobotState
        from sensor_msgs.msg import JointState

        self.live = bool(live)
        self.clock = clock
        self._rclpy = rclpy
        self._owns_context = not rclpy.ok()
        if self._owns_context:
            from rclpy.signals import SignalHandlerOptions
            # main owns SIGINT/SIGTERM so cancellation runs while ROS is still
            # alive. rclpy's default handlers would shut the context down first.
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("daniel_cups_robot")
        self._lock = threading.Lock()
        self._state = None
        self._state_error = None
        self._width = None
        self._width_at = None
        self._active = None
        self._stop_future = None
        self._publisher = None
        self._clients = {}
        self._controller_status = None
        self.node.create_subscription(FrankaRobotState,
            "/franka_robot_state_broadcaster/robot_state", self._on_state, qos_profile_sensor_data)
        self.node.create_subscription(JointState, "/franka_gripper/joint_states", self._on_width, 10)
        if self.live:
            from geometry_msgs.msg import PoseStamped
            from franka_msgs.action import Grasp, Move
            from rclpy.action import ActionClient
            from std_srvs.srv import Trigger
            self._pose_type = PoseStamped
            self._grasp_type, self._move_type = Grasp, Move
            self._trigger_type = Trigger
            self._publisher = self.node.create_publisher(PoseStamped, "/cartesian_stream_controller/target", 10)
            self._clients = {"grasp": ActionClient(self.node, Grasp, "/franka_gripper/grasp"),
                             "open": ActionClient(self.node, Move, "/franka_gripper/move")}
            self._stop_client = self.node.create_client(Trigger, "/franka_gripper/stop")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._executor.spin, name="cups-ros", daemon=True)
        self._thread.start()
        try:
            deadline = self.clock() + timeout
            while self._state is None:
                if self.clock() >= deadline:
                    reason = self._state_error or "No full FrankaRobotState on /franka_robot_state_broadcaster/robot_state"
                    raise RuntimeError(reason)
                time.sleep(.02)
            if self.live:
                from controller_status import ControllerStatus
                self._controller_status = ControllerStatus(self.node)
                try:
                    self._controller_status.__enter__()
                except RuntimeError as exc:
                    raise ControllerStatusError(exc) from exc
        except BaseException:
            self.close()
            raise

    def _on_state(self, msg):
        try:
            pose = pose_array(msg.o_t_ee)
            f_t_ee = pose_matrix(pose_array(msg.f_t_ee))
            names = list(msg.measured_joint_state.name)
            q = np.asarray(msg.measured_joint_state.position, dtype=float)
            expected = [f"fr3_joint{i}" for i in range(1, 8)]
            if names and set(expected).issubset(names):
                q = q[[names.index(name) for name in expected]]
            elif names:
                raise ValueError(f"Unrecognized Franka arm joint names: {names}")
            if q.shape != (7,) or not np.isfinite(q).all():
                raise ValueError("Robot state does not contain seven measured arm joints")
            frame = msg.o_t_ee.header.frame_id
            if frame not in ("fr3_link0", "base"):
                raise ValueError(f"Unexpected measured base frame {frame!r}")
            errors = [name for name in msg.current_errors.get_fields_and_field_types()
                      if bool(getattr(msg.current_errors, name))]
            state = dict(pose=pose, q=q, F_T_EE=f_t_ee, frame=frame,
                         robot_mode=int(msg.robot_mode), errors=errors, received_at=self.clock())
            state.update(_optional_state_diagnostics(msg))
            with self._lock:
                self._state, self._state_error = state, None
        except (ValueError, AttributeError, IndexError) as exc:
            with self._lock:
                self._state_error = str(exc)

    def _on_width(self, msg):
        width = float(sum(msg.position))
        if len(msg.position) != 2 or not np.isfinite(width) or width < 0 or width > .081:
            return
        with self._lock:
            self._width, self._width_at = width, self.clock()

    def snapshot(self):
        with self._lock:
            if self._state_error:
                raise RuntimeError(self._state_error)
            if self._state is None:
                raise RuntimeError("No measured full robot state")
            result = {key: value.copy() if isinstance(value, (np.ndarray, list, dict)) else value
                      for key, value in self._state.items()}
            result.update(age=self.clock() - result["received_at"], width=self._width,
                          width_age=float("inf") if self._width_at is None else self.clock() - self._width_at)
            return result

    def _require_live(self):
        if not self.live:
            raise RuntimeError("Preview mode does not publish robot or gripper commands")

    def check_controller(self, state=None):
        """Read cached controller health only; preview creates no watcher."""
        if not self.live:
            return None
        try:
            if self._controller_status is None:
                raise RuntimeError("Controller status unavailable for cartesian_stream_controller")
            return self._controller_status.check()
        except RuntimeError as exc:
            # Only an explicitly supplied command/loop sample is evidence here.
            # A fresh snapshot would describe a different instant than the gate.
            raise ControllerStatusError(exc, state) from exc

    def interfaces(self):
        """Read-only ROS graph and measurement checks, without creating action clients."""
        from rclpy.action.graph import get_action_names_and_types
        actions = dict(get_action_names_and_types(self.node))
        state = self.snapshot()
        required = {'/franka_gripper/grasp': 'franka_msgs/action/Grasp',
                    '/franka_gripper/move': 'franka_msgs/action/Move'}
        missing = [name for name, kind in required.items() if kind not in actions.get(name, ())]
        subscribers = self.node.count_subscribers('/cartesian_stream_controller/target')
        width_fresh = state['width'] is not None and state['width_age'] <= .5
        return dict(ready=not missing and subscribers > 0 and width_fresh and state['age'] <= .2,
                    advertised_gripper_actions=[name for name in required if name not in missing],
                    missing_gripper_actions=missing, target_subscribers=subscribers,
                    gripper_width_fresh=width_fresh, robot_state_fresh=state['age'] <= .2)

    def send_pose(self, pose):
        self._require_live()
        state = self.snapshot()
        check_robot_state(state)
        self.check_controller(state=state)
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-8:
            raise ValueError("Expected a finite EE target")
        if np.linalg.norm(pose[:3] - state["pose"][:3]) > .15:
            raise ValueError("EE target is more than 15 cm from the measured pose")
        msg = self._pose_type()
        msg.header.frame_id = "fr3_link0"
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, pose[:3])
        q = pose[3:] / np.linalg.norm(pose[3:])
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = map(float, q)
        self._publisher.publish(msg)

    def gripper_start(self, kind, width, force=20.):
        self._require_live()
        if kind not in self._clients or not np.isfinite([width, force]).all() or not 0 <= width <= .08:
            raise ValueError("Expected grasp/open and a width in [0, 0.08] metres")
        if self._active is not None:
            self.gripper_poll(self._active)
            if self._active.terminal is None:
                raise RuntimeError("Previous gripper action has not terminated")
        state = self.snapshot()
        if state["width_age"] > .5 or state["age"] > .2:
            raise RuntimeError("Fresh arm and gripper measurements are required")
        self.check_controller(state=state)
        client = self._clients[kind]
        if not client.server_is_ready():
            raise RuntimeError(f"Franka gripper {kind} action server unavailable")
        if kind == "grasp":
            if width <= 0 or not 0 < force <= 70:
                raise ValueError("Grasp width must be positive and force must be in (0, 70] N")
            goal = self._grasp_type.Goal(width=float(width), speed=.03, force=float(force))
            goal.epsilon.inner = min(.005, float(width) / 2.)
            # Any object the hand meets on the way counts as held.
            goal.epsilon.outer = .08 - float(width)
        else:
            goal = self._move_type.Goal(width=float(width), speed=.03)
        handle = GripperHandle(kind, self.clock(), client.send_goal_async(goal))
        self._stop_future = None
        self._active = handle
        return handle

    def _request_stop(self):
        if self._stop_future is None and self._stop_client.service_is_ready():
            self._stop_future = self._stop_client.call_async(self._trigger_type.Request())

    def gripper_cancel(self, handle):
        self._require_live()
        if handle is None or handle.terminal is not None:
            return
        if not handle.cancel_requested:
            handle.cancel_requested, handle.cancel_at = True, self.clock()
        # Latch this even before send_goal's acknowledgment. Polling will cancel
        # that exact goal once its handle becomes available; no future is dropped.
        self.gripper_poll(handle)

    def gripper_poll(self, handle):
        if handle is None:
            return {"status": "cancelled", "error": "", "width": self._width,
                    "width_age": float("inf") if self._width_at is None else self.clock() - self._width_at}
        if handle.terminal is None:
            try:
                if handle.goal is None and handle.send_future.done():
                    handle.goal = handle.send_future.result()
                    if not handle.goal.accepted:
                        handle.terminal = {"status": "rejected", "error": "Gripper goal rejected"}
                    else:
                        handle.result_future = handle.goal.get_result_async()
                if handle.cancel_requested and handle.goal is not None and handle.goal.accepted and handle.cancel_future is None:
                    handle.cancel_future = handle.goal.cancel_goal_async()
                if handle.result_future is not None and handle.result_future.done():
                    response = handle.result_future.result()
                    result = response.result
                    if response.status == 5:
                        status, error = "cancelled", result.error
                    elif response.status == 4 and result.success and not result.error:
                        status, error = "succeeded", ""
                    elif response.status == 6 and not result.success:
                        status, error = "failed", result.error
                    else:
                        status, error = "error", result.error or "Inconsistent gripper terminal result"
                    handle.terminal = {"status": status, "error": error, "ros_status": response.status,
                                       "action_success": bool(result.success)}
                if handle.terminal is None:
                    if not handle.cancel_requested and self.clock() - handle.sent_at > 10.:
                        handle.cancel_requested, handle.cancel_at = True, self.clock()
                    if handle.cancel_requested and self.clock() - handle.cancel_at > 1.:
                        self._request_stop()
                    if handle.cancel_requested and self.clock() - handle.cancel_at > 5.:
                        # This is not a confirmed stop. Never allow another action
                        # on the basis of a cancel ACK or the expiry of a timeout.
                        return {"status": "timeout", "error": "Gripper terminal state unconfirmed",
                                "width": self._width, "width_age": float("inf")}
            except Exception as exc:
                self._request_stop()
                return {"status": "error", "error": str(exc), "width": self._width,
                        "width_age": float("inf")}
        result = dict(handle.terminal or {"status": "pending", "error": ""})
        result.update(width=self._width,
                      width_age=float("inf") if self._width_at is None else self.clock() - self._width_at)
        return result

    def close(self):
        try:
            if self.live and self._active is not None and self._active.terminal is None:
                try:
                    self.gripper_cancel(self._active)
                    deadline = self.clock() + 2.
                    while self._active.terminal is None and self.clock() < deadline:
                        self.gripper_poll(self._active)
                        time.sleep(.01)
                finally:
                    if self._active.terminal is None:
                        self._request_stop()
        finally:
            # Every local resource is released even when transport cancellation,
            # the stop service, or executor shutdown raises during teardown.
            try:
                if hasattr(self, "_executor"):
                    try:
                        self._executor.shutdown(timeout_sec=1.)
                    finally:
                        self._thread.join(timeout=1.)
            finally:
                try:
                    # Destroy the watcher's timer/client only after the executor
                    # has stopped using callbacks. Cancelling a gripper above
                    # deliberately remains allowed after controller inactivity.
                    watcher = getattr(self, '_controller_status', None)
                    if watcher is not None:
                        watcher.close()
                finally:
                    try:
                        self.node.destroy_node()
                    finally:
                        if self._owns_context:
                            self._rclpy.try_shutdown()
