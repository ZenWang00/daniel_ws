import math
import unittest

from xbox_teleop import Teleop


class TeleopTests(unittest.TestCase):
    lower = (0.0, -0.7, 0.02)
    upper = (0.85, 0.7, 0.90)
    center = (0.0, 0.0, 0.0)
    forward = (1.0, 0.0, 0.0)
    xyz = (0.4, -0.1, 0.45)
    quat = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))
    period = 0.02
    max_step = 0.03 * period

    def setUp(self):
        self.teleop = Teleop(self.lower, self.upper)

    def step(self, sticks=center, held=True, *, reset=False, dt=period,
             xyz=xyz, quat=quat, age=0.0):
        return self.teleop.step(sticks, held, reset, dt, (xyz, quat, age))

    def arm(self, **feedback):
        self.assertIsNone(self.step(held=False, **feedback))
        self.assertIsNone(self.step(**feedback))

    def assert_forward_motion(self, command, start, orientation):
        self.assertIsNotNone(command)
        target, quat = command
        self.assertGreater(target[0], start[0])
        self.assertLessEqual(math.dist(target, start), self.max_step + 1e-12)
        self.assertAlmostEqual(target[1], start[1])
        self.assertAlmostEqual(target[2], start[2])
        # Opposite unit quaternions encode the same orientation.
        dot = sum(a * b for a, b in zip(quat, orientation))
        self.assertAlmostEqual(abs(dot), 1.0)

    def test_held_on_start_cannot_enable(self):
        self.assertIsNone(self.step(reset=True))
        self.assertIsNone(self.step())
        self.assertIsNone(self.step(self.forward))
        self.arm()
        self.assert_forward_motion(self.step(self.forward), self.xyz, self.quat)

    def test_press_with_stick_deflected_requires_new_neutral_press(self):
        self.assertIsNone(self.step(held=False))
        self.assertIsNone(self.step(self.forward))
        self.assertIsNone(self.step())
        self.assertIsNone(self.step(self.forward))
        self.arm()
        self.assert_forward_motion(self.step(self.forward), self.xyz, self.quat)

    def test_arming_with_centered_sticks_does_not_publish(self):
        self.arm()
        for _ in range(5):
            self.assertIsNone(self.step())
        self.assert_forward_motion(self.step(self.forward), self.xyz, self.quat)

    def test_diagonal_motion_respects_euclidean_speed_and_holds_orientation(self):
        self.arm()
        measured = self.xyz
        angle = math.pi / 4 + 0.01
        measured_quat = (0.0, math.sin(angle), 0.0, math.cos(angle))
        for _ in range(10):
            command = self.step((1.0, 1.0, -1.0), xyz=measured, quat=measured_quat)
            self.assertIsNotNone(command)
            target, quat = command
            for index, sign in enumerate((1, 1, -1)):
                self.assertGreater(sign * (target[index] - measured[index]), 0.0)
            self.assertLessEqual(math.dist(target, measured), self.max_step + 1e-12)
            self.assertAlmostEqual(abs(sum(a * b for a, b in zip(quat, self.quat))), 1.0)
            measured = tuple(target)

    def test_approaching_workspace_boundary_from_inside(self):
        start = (self.upper[0] - 2.5 * self.max_step, self.xyz[1], self.xyz[2])
        self.arm(xyz=start)
        previous = start
        for _ in range(5):
            command = self.step(self.forward, xyz=previous)
            if command is None:
                continue
            target, _ = command
            self.assertGreaterEqual(target[0], previous[0])
            self.assertLessEqual(target[0], self.upper[0])
            self.assertLessEqual(math.dist(target, previous), self.max_step + 1e-12)
            self.assertAlmostEqual(target[1], start[1])
            self.assertAlmostEqual(target[2], start[2])
            previous = tuple(target)
        self.assertGreater(previous[0], start[0])

    def test_release_stops_then_rearm_uses_new_measured_pose(self):
        self.arm()
        self.assert_forward_motion(self.step(self.forward), self.xyz, self.quat)
        self.assertIsNone(self.step(self.forward, held=False, reset=True))
        new_xyz = (0.51, 0.2, 0.33)
        new_quat = (0.0, 0.0, 1.0, 0.0)
        self.arm(xyz=new_xyz, quat=new_quat)
        self.assert_forward_motion(self.step(self.forward, xyz=new_xyz, quat=new_quat),
                                   new_xyz, new_quat)

    def test_cannot_arm_from_outside_workspace(self):
        outside = (self.upper[0] + 0.001, *self.xyz[1:])
        self.assertIsNone(self.step(held=False, xyz=outside))
        self.assertIsNone(self.step(xyz=outside))
        self.assertIsNone(self.step(self.forward, xyz=outside))
        self.assertIsNone(self.step(self.forward))

    def test_faults_require_release_and_rearm(self):
        for reason, kwargs in (
            ('stale pose', {'age': 0.20}),
            ('loop stall', {'dt': 0.11}),
            ('input reset while held', {'reset': True}),
            ('tracking error', {'xyz': (self.xyz[0] + 0.04, *self.xyz[1:])}),
            ('invalid measurement', {'xyz': (math.nan, *self.xyz[1:])}),
            ('invalid orientation', {'quat': (0.0, 0.0, 0.0, 0.0)}),
        ):
            with self.subTest(reason=reason):
                self.teleop = Teleop(self.lower, self.upper)
                self.arm()
                self.assert_forward_motion(self.step(self.forward), self.xyz, self.quat)
                self.assertIsNone(self.step(self.forward, **kwargs))
                self.assertIsNone(self.step())
                self.assertIsNone(self.step(self.forward))
                self.arm()
                self.assert_forward_motion(self.step(self.forward), self.xyz, self.quat)


if __name__ == '__main__':
    unittest.main()
