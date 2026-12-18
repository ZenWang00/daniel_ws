#!/usr/bin/env python3
"""Remote client for franka_stream (cartesian_stream_controller on the robot PC).

Library:
    from franka_client import Franka
    r = Franka()
    xyz, quat = r.pose()                 # measured O_T_EE in fr3_link0; quat = [x, y, z, w]
    r.stream(xyz + [0, 0, 0.001])        # non-blocking: call it in your loop (>= 10 Hz)
    r.move_to([0.4, 0.0, 0.3])           # blocking, interpolated at `speed`
    r.open(); r.close(force=20); r.width()
    r.recover()                          # after a reflex (e.g. collision)

CLI:
    ./franka_client.py pose
    ./franka_client.py move X Y Z [QX QY QZ QW]
    ./franka_client.py open | close | recover

Before: source setup.bash (ROS 2 Jazzy, franka_msgs from ./franka.sh setup, DDS settings).
"""
import os
import sys
import threading
import time

os.environ.setdefault('ROS_DOMAIN_ID', '77')  # same default as franka.sh / setup.bash

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402

CONTROLLER = 'cartesian_stream_controller'


def slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = np.dot(q0, q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        a = np.arccos(d)
        q = (np.sin((1 - s) * a) * q0 + np.sin(s * a) * q1) / np.sin(a)
    return q / np.linalg.norm(q)


def angle_between(q0, q1):
    return 2 * np.arccos(min(1.0, abs(float(np.dot(q0, q1)))))


class Franka:
    def __init__(self, timeout=10.0):
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node('franka_client')
        self._pose = None
        self._width = None
        self._quat_cmd = None
        self._clients = {}
        self.node.create_subscription(PoseStamped, '/franka_robot_state_broadcaster/current_pose',
                                      self._on_pose, qos_profile_sensor_data)
        self.node.create_subscription(JointState, '/franka_gripper/joint_states', self._on_gripper, 10)
        self._pub = self.node.create_publisher(PoseStamped, f'/{CONTROLLER}/target', 10)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        end = time.monotonic() + timeout
        while self._pose is None:
            if time.monotonic() > end:
                self.shutdown()
                raise RuntimeError('No robot pose: is ./franka.sh start running? Same ROS_DOMAIN_ID? setup.bash sourced?')
            time.sleep(0.05)

    def _spin(self):
        try:
            self._executor.spin()
        except Exception:  # context shut down
            pass

    # ---------------------------------------------------------------- state
    def _on_pose(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        self._pose = (np.array([p.x, p.y, p.z]), np.array([o.x, o.y, o.z, o.w]), time.monotonic())

    def _on_gripper(self, msg):
        self._width = float(sum(msg.position))

    def pose(self):
        """Measured pose: (xyz [m], quat [x, y, z, w]) in fr3_link0."""
        xyz, quat, _ = self._pose
        return xyz.copy(), quat.copy()

    def pose_with_age(self):
        """Measured pose and seconds since its local reception, from the same sample."""
        xyz, quat, received = self._pose
        return xyz.copy(), quat.copy(), time.monotonic() - received

    def width(self):
        """Gripper opening [m] (None before the first message)."""
        return self._width

    # ---------------------------------------------------------------- arm
    def stream(self, xyz, quat=None):
        """Send one absolute target. Without quat: keep the last commanded orientation.
        If targets stop for 0.2 s the robot brakes and holds."""
        if quat is None:
            quat = self._quat_cmd if self._quat_cmd is not None else self.pose()[1]
        self._quat_cmd = np.asarray(quat, float) / np.linalg.norm(quat)
        msg = PoseStamped()
        msg.header.frame_id = 'fr3_link0'
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, xyz)
        o = msg.pose.orientation
        o.x, o.y, o.z, o.w = map(float, self._quat_cmd)
        self._pub.publish(msg)

    def move_to(self, xyz, quat=None, speed=0.1, angular_speed=0.5, tol=0.002, timeout=5.0):
        """Straight line + slerp from the current pose; returns True when within tol."""
        start, q_start = self.pose()
        goal = np.asarray(xyz, float)
        q_goal = q_start if quat is None else np.asarray(quat, float) / np.linalg.norm(quat)
        duration = max(np.linalg.norm(goal - start) / speed, angle_between(q_start, q_goal) / angular_speed)
        t0, rate = time.monotonic(), 0.01
        while (s := (time.monotonic() - t0) / duration if duration > 0 else 1.0) < 1.0:
            self.stream(start + s * (goal - start), slerp(q_start, q_goal, s))
            time.sleep(rate)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.stream(goal, q_goal)
            xyz_now, q_now = self.pose()
            if np.linalg.norm(xyz_now - goal) < tol and angle_between(q_now, q_goal) < 10 * tol:
                return True
            time.sleep(rate)
        return False

    # ---------------------------------------------------------------- gripper
    def _action(self, name, action_type, goal, wait, timeout=10.0):
        if name not in self._clients:
            self._clients[name] = ActionClient(self.node, action_type, name)
        client = self._clients[name]
        if not client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f'Action {name} not available')
        future = client.send_goal_async(goal)
        if not wait:
            return None
        end = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > end:
                raise RuntimeError(f'{name}: no answer')
            time.sleep(0.01)
        result = future.result().get_result_async()
        while not result.done():
            if time.monotonic() > end:
                raise RuntimeError(f'{name}: timeout')
            time.sleep(0.01)
        return result.result().result

    def move_gripper(self, width, speed=0.1, wait=True):
        from franka_msgs.action import Move
        return self._action('/franka_gripper/move', Move, Move.Goal(width=float(width), speed=speed), wait)

    def grasp(self, width=0.0, force=20.0, speed=0.1, wait=True):
        """Close at `force` [N]; large epsilon: holds whatever the object width is."""
        from franka_msgs.action import Grasp
        goal = Grasp.Goal(width=float(width), speed=speed, force=float(force))
        goal.epsilon.inner = goal.epsilon.outer = 0.1
        return self._action('/franka_gripper/grasp', Grasp, goal, wait)

    def open(self, wait=True):
        return self.move_gripper(0.08, wait=wait)

    def close(self, force=20.0, wait=True):
        return self.grasp(0.0, force, wait=wait)

    # ---------------------------------------------------------------- errors
    def recover(self):
        """Clear a reflex and restart the controller from the measured pose."""
        from controller_manager_msgs.srv import SwitchController
        from franka_msgs.action import ErrorRecovery
        cli = self.node.create_client(SwitchController, '/controller_manager/switch_controller')

        def switch(**kw):
            if not cli.wait_for_service(timeout_sec=5.0):
                raise RuntimeError('controller_manager not available')
            f = cli.call_async(SwitchController.Request(strictness=SwitchController.Request.BEST_EFFORT, **kw))
            while not f.done():
                time.sleep(0.01)
        switch(deactivate_controllers=[CONTROLLER])
        self._action('/action_server/error_recovery', ErrorRecovery, ErrorRecovery.Goal(), True)
        switch(activate_controllers=[CONTROLLER])
        self._quat_cmd = None

    def shutdown(self):
        self._executor.shutdown(timeout_sec=1.0)
        self._thread.join(timeout=1.0)
        self.node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ''), [float(a) for a in sys.argv[2:]]
    if cmd not in ('pose', 'move', 'open', 'close', 'recover') or (cmd == 'move' and len(args) not in (3, 7)):
        print(__doc__.split('CLI:')[1].split('Needs')[0])
        sys.exit(2)
    r = Franka()
    if cmd == 'pose':
        xyz, quat = r.pose()
        print('xyz ', np.round(xyz, 4), '\nquat', np.round(quat, 4), '[x y z w]\nwidth', r.width())
    elif cmd == 'move':
        print('REACHED' if r.move_to(args[:3], args[3:] or None) else 'NOT REACHED', np.round(r.pose()[0], 4))
    else:
        getattr(r, cmd)()
    r.shutdown()
