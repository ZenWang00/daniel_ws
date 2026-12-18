#!/usr/bin/env python3
"""Translate the FR3 end effector with a USB Xbox controller. Default: input preview."""
import argparse
from contextlib import ExitStack
import sys
import time

import numpy as np

from xbox_input import XboxPad

PERIOD = 0.02  # 50 Hz
DEADZONE = 0.15
MAX_SPEED = 0.03  # m/s, including diagonal motion


def stick_velocity(sticks):
    sticks = np.asarray(sticks)
    magnitude = np.clip((np.abs(sticks) - DEADZONE) / (1 - DEADZONE), 0, 1)
    direction = np.sign(sticks) * magnitude
    return direction * (MAX_SPEED / max(1.0, np.linalg.norm(direction)))


class Teleop:
    def __init__(self, lower, upper):
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        self.disarm('Release LB and center sticks')

    def disarm(self, reason):
        self.ready = False
        self.target = None
        self.moved = False
        self.status = reason

    def step(self, sticks, held, reset, dt, pose):
        """Return the next absolute target, or None to suppress publication."""
        xyz, quat, age = pose
        if not 0 < dt <= 0.1 or not 0 <= age < 0.2:
            self.disarm('Waiting for fresh pose and control loop')
            return
        if not (np.all(np.isfinite(xyz)) and np.all(np.isfinite(quat)) and
                0.99 <= np.linalg.norm(quat) <= 1.01):
            self.disarm('Invalid robot pose')
            return
        if np.any(xyz < self.lower) or np.any(xyz > self.upper):
            self.disarm('Robot outside controller workspace')
            return
        if reset:
            self.disarm('Release LB and center sticks')
        velocity = stick_velocity(sticks)
        centered = not np.any(velocity)
        if not held:
            self.disarm('Ready: hold LB' if centered else 'Center sticks')
            self.ready = centered
            return
        if self.target is None:
            if self.ready and centered:
                self.target = np.array(xyz, dtype=float)
                self.quat = np.array(quat, dtype=float)
                self.status = 'Enabled'
            else:
                self.status = 'Release LB and center sticks'
            self.ready = False
            return

        candidate = np.clip(self.target + velocity * dt, self.lower, self.upper)
        if (np.linalg.norm(candidate - xyz) > 0.02 or
                abs(np.dot(quat, self.quat)) / (np.linalg.norm(quat) * np.linalg.norm(self.quat))
                < np.cos(0.12 / 2)):
            self.disarm('Tracking error: release LB')
            return
        if not centered:
            self.moved = True
        if self.moved:
            self.target = candidate
            return self.target, self.quat


def live_workspace(robot):
    """Read the configured bounds from the controller that accepts the targets."""
    from rcl_interfaces.srv import GetParameters
    from franka_client import CONTROLLER

    service = robot.node.create_client(GetParameters, f'/{CONTROLLER}/get_parameters')
    try:
        if not service.wait_for_service(timeout_sec=5):
            raise RuntimeError('Controller parameter service unavailable. Check terminal 1.')
        request = GetParameters.Request(names=['workspace_min', 'workspace_max'])
        future = service.call_async(request)
        limit = time.monotonic() + 5
        while not future.done():
            if time.monotonic() >= limit:
                raise RuntimeError('Timed out reading controller workspace.')
            time.sleep(0.02)
        bounds = np.array([v.double_array_value for v in future.result().values])
        if (bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)) or
                np.any(bounds[0] >= bounds[1])):
            raise RuntimeError('Controller returned invalid workspace bounds.')
        return bounds
    finally:
        robot.node.destroy_client(service)


def run(device, live):
    with ExitStack() as resources:
        pad = resources.enter_context(XboxPad(device))
        print(f'{pad.name} ({device})', flush=True)
        if live:
            from franka_client import Franka

            robot = Franka()
            resources.callback(robot.shutdown)
            teleop = Teleop(*live_workspace(robot))
            print('LIVE: FR3 base frame, max 3 cm/s. Release LB and center sticks.', flush=True)
        else:
            # The preview follows each target exactly, without connecting to ROS.
            teleop = Teleop(np.full(3, -np.inf), np.full(3, np.inf))
            preview_pose = (np.zeros(3), np.array([0., 0., 0., 1.]), 0.)
            print('PREVIEW: USB input only. Release LB and center sticks.', flush=True)
        last_tick = time.monotonic() - PERIOD
        last_display = None
        last_print = 0.0
        while True:
            sticks, held, reset = pad.read()
            now = time.monotonic()
            pose = robot.pose_with_age() if live else preview_pose
            command = teleop.step(sticks, held, reset, now - last_tick, pose)
            last_tick = now
            if command is not None:
                if live:
                    robot.stream(*command)
                else:
                    preview_pose = (*command, 0.)
            # Show stick direction even before enabling. Rate-limit terminal output.
            if now - last_print >= 0.12:
                x, y, z = stick_velocity(sticks) * 100
                display = (f'{teleop.status} | LB={int(held)} | sticks cm/s '
                           f'X {x:+.1f}  Y {y:+.1f}  Z {z:+.1f}')
                if display != last_display:
                    print(display, flush=True)
                    last_display = display
                last_print = now
            time.sleep(max(0., PERIOD - (time.monotonic() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='send targets to the running FR3 controller')
    parser.add_argument('--device', default='/dev/input/js0', help='Linux USB joystick device')
    args = parser.parse_args()
    try:
        run(args.device, args.live)
    except KeyboardInterrupt:
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f'Teleop stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
