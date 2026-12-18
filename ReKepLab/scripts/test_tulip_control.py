"""V4 Stage 2 numerical checks, independent of Isaac and the gamepad."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ReKep"))
from tulip_control import LOCK_ALPHA, UNLOCK_RADIUS, TulipControl, alpha, beta, physical_radius


class TulipControlTest(unittest.TestCase):
    def setUp(self):
        self.bases = np.array([[0., 0., 0.], [.35, 0., 0.]])
        self.mouths = self.bases + [0., 0., .14]

    def control(self, xy, z=.225, *, axis=(0., 0., 1.), **options):
        bottom = np.r_[xy, z]
        top = bottom + .40 * np.array(axis)
        # A nonidentity wrist orientation and asymmetric offset test the rigid grasp.
        pose = np.r_[bottom + [.012, -.018, .20],
                     Rotation.from_euler("xyz", [.4, .3, -1.]).as_quat()]
        return TulipControl(bottom, top, pose, self.mouths, self.bases, [1., 0., 0.],
                            [-.6, -.6], [.6, .6], speed=1., **options)

    def step(self, control, direction, length):
        return control.step(direction, length, self.mouths, self.bases)

    def test_nominal_clearance_and_virtual_to_physical_map(self):
        control = self.control([-.20, 0.])
        for r, xy, z in ((.10, .02013, .1897), (.07054, .00464, .14),
                         (0., 0., .022)):
            tip = control.nominal_tip(0, [r, 0.])
            np.testing.assert_allclose(tip, [xy, 0., z], atol=.00006)
            self.assertAlmostEqual(tip[0], physical_radius(r))
        self.assertAlmostEqual(.025 - .0035 - physical_radius(.07054), .01686, places=5)
        self.assertEqual(alpha(0.), 1.)
        self.assertEqual(beta(0.), 0.)
        self.assertAlmostEqual(alpha(UNLOCK_RADIUS), LOCK_ALPHA)

    def test_two_different_rims_use_shared_transit_and_own_base(self):
        self.mouths[1, 2] += .02
        self.bases[1, 2] += .006
        control = self.control([-.20, 0.])
        self.assertAlmostEqual(control.safe_height, .245)
        self.assertAlmostEqual(control.tip_height(0, 0.), .022)
        self.assertAlmostEqual(control.tip_height(1, 0.), .028)
        self.assertAlmostEqual(control.tip_height(0, 1.), control.tip_height(1, 1.))
        # Scene keypoints are refreshed on the running instance.
        self.mouths[1, 1] = self.bases[1, 1] = .01
        self.step(control, [1., 0.], .001)
        np.testing.assert_allclose(control.nominal_tip(1, [.35, .01]), [.35, .01, .028])

    def test_rigid_grasp_and_upright_post_blend(self):
        bottom = np.array([-.30, .04, .23])
        axis = Rotation.from_euler("y", .15).apply([0., 0., 1.])
        control = self.control(bottom[:2], bottom[2], axis=axis)
        start = control.pose.copy()
        tcp_rotation = Rotation.from_quat(start[3:])
        axis_tcp = tcp_rotation.inv().apply(axis)
        np.testing.assert_allclose(control.tip_command, bottom, atol=1e-14)
        self.step(control, [1., 0.], .16)
        self.assertGreaterEqual(control.blend_travel, control.blend_length)
        np.testing.assert_allclose(control.tip_command, control.nominal_tip(control.active, control.u),
                                   atol=1e-14)
        np.testing.assert_allclose(Rotation.from_quat(control.pose[3:]).apply(axis_tcp),
                                   [0., 0., 1.], atol=1e-14)

    def test_horizontal_and_tip_up_grasps_start_at_measured_pose_without_relabeling(self):
        bottom = np.array([-.30, .04, .23])
        pose = np.r_[bottom + [.012, -.018, .20],
                     Rotation.from_euler("xyz", [.4, .3, -1.]).as_quat()]
        for axis in ([1., 0., 0.], [.8, 0., -.6], [0., 0., -1.]):
            with self.subTest(axis=axis):
                control = self.control(bottom[:2], bottom[2], axis=axis)
                np.testing.assert_array_equal(control.pose, pose)
                np.testing.assert_allclose(control.tip_command, bottom, atol=1e-14)
                local_tip = Rotation.from_quat(pose[3:]).inv().apply(bottom - pose[:3])
                np.testing.assert_allclose(control._key_in_tcp, local_tip, atol=1e-14)
                np.testing.assert_array_equal(self.step(control, [0., 0.], 2.), pose)

    def test_nonpositive_z_initial_axes_advance_smoothly_to_the_original_upright_goal(self):
        for axis in ([1., 0., 0.], [.8, 0., -.6], [0., 0., -1.]):
            with self.subTest(axis=axis):
                control = self.control([-.30, .04], .23, axis=axis)
                initial = control.pose.copy()
                local_axis = Rotation.from_quat(initial[3:]).inv().apply(axis)
                advanced = self.step(control, [1., 0.], .0001)
                distance = np.linalg.norm(advanced[:3] - initial[:3])
                angle = (Rotation.from_quat(advanced[3:]) *
                         Rotation.from_quat(initial[3:]).inv()).magnitude()
                self.assertGreater(distance, 0.)
                self.assertLess(distance, .005)
                self.assertLess(angle, .01)
                np.testing.assert_array_equal(self.step(control, [0., 0.], 2.), advanced)
                self.step(control, [1., 0.], .16)
                np.testing.assert_allclose(Rotation.from_quat(control.pose[3:]).apply(local_axis),
                                           [0., 0., 1.], atol=1e-14)
                np.testing.assert_allclose(control.tip_command,
                                           control.nominal_tip(control.active, control.u), atol=1e-14)

    def test_coincident_or_nonfinite_stem_endpoints_are_rejected(self):
        for axis in ([0., 0., 0.], [np.nan, 0., 1.], [np.inf, 0., 1.]):
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                self.control([-.30, .04], .23, axis=axis)

    def test_entry_starts_at_previous_command_but_calibrates_measured_grasp(self):
        baseline = self.control([-.20, .04])
        previous = baseline.pose.copy()
        previous[:3] += [.015, -.01, .02]
        previous[3:] = (Rotation.from_rotvec([.15, -.06, 0.])
                        * Rotation.from_quat(previous[3:])).as_quat()
        control = self.control([-.20, .04], previous_command=previous)
        np.testing.assert_array_equal(control.key_to_tcp, baseline.key_to_tcp)
        np.testing.assert_array_equal(control.u, baseline.u)
        np.testing.assert_array_equal(self.step(control, [0., 0.], 2.), previous)
        self.step(control, [1., 0.], .15)
        self.step(baseline, [1., 0.], .15)
        np.testing.assert_allclose(control.pose, baseline.pose, atol=1e-14)
        np.testing.assert_allclose(control.tip_command, baseline.tip_command, atol=1e-14)

    def test_35cm_retract_unlock_switch_and_freeze(self):
        control = self.control([.01, 0.], .025)
        favored_while_locked = False
        for _ in range(1500):
            previous = control.pose.copy()
            self.step(control, [1., 0.], .0001)
            if control.active == 1:
                # The sample that changes active target has exactly zero pose jump.
                np.testing.assert_array_equal(control.pose, previous)
                self.assertEqual(control.blend_travel, 0.)
                break
            favored_while_locked |= control.locked and control.beliefs[1] - control.beliefs[0] > .1
        self.assertEqual(control.active, 1)
        self.assertTrue(favored_while_locked)
        self.assertAlmostEqual(control.u[0], .1309, places=4)
        self.assertAlmostEqual(control.beliefs[1], .949, places=3)
        self.assertAlmostEqual(control.tip_height(0, control.u[0]) - .14, .0749, places=4)
        beliefs = control.beliefs.copy()
        evidence = control.evidence.copy()
        for _ in range(5):
            np.testing.assert_array_equal(self.step(control, [0., 0.], .05), previous)
        np.testing.assert_array_equal(control.beliefs, beliefs)
        np.testing.assert_array_equal(control.evidence, evidence)
        self.assertEqual(control.blend_travel, 0.)

    def test_change_of_mind_and_evidence_step_size(self):
        self.bases[1, 0] = self.mouths[1, 0] = .40
        results = []
        for length in (.005, .0005):
            control = self.control([-.10, 0.])
            for direction, distance in ((1., .25), (-1., .05)):
                for _ in range(round(distance / length)):
                    self.step(control, [direction, 0.], length)
            self.assertAlmostEqual(control.beliefs[0], .720, places=3)
            results.append(control.evidence.copy())
        np.testing.assert_allclose(results[0], results[1], atol=1e-12)

    def test_release_during_entry_and_post_blend_exact_retrace(self):
        control = self.control([-.25, .02], z=.05)
        desired = control.nominal_tip(0, control.u)
        offset = control.tip_command - desired
        self.assertAlmostEqual(control.blend_length, 1.5 * np.linalg.norm(offset) / 2.2)
        self.step(control, [1., 0.], .01)
        x = .01 / control.blend_length
        np.testing.assert_allclose(control.tip_command, control.nominal_tip(0, control.u)
                                   + offset * (1. - 3. * x**2 + 2. * x**3))
        previous = control.pose.copy()
        np.testing.assert_array_equal(self.step(control, [0., 0.], 5.), previous)
        self.assertAlmostEqual(control.blend_travel, .01)
        self.step(control, [1., 0.], .15)
        previous = control.pose.copy()
        self.step(control, [.5, .2], .03)
        self.step(control, [-.5, -.2], .03)
        np.testing.assert_allclose(control.pose, previous, atol=1e-14)

    def test_workspace_clamp_freezes_evidence_and_pose(self):
        control = self.control([-.59, 0.])
        self.step(control, [-1., 0.], .02)
        previous = control.pose.copy()
        evidence = control.evidence.copy()
        np.testing.assert_allclose(control.u, [-.6, 0.])
        np.testing.assert_array_equal(self.step(control, [-1., 0.], .02), previous)
        np.testing.assert_array_equal(control.evidence, evidence)
        self.assertAlmostEqual(control.blend_travel, .01)


if __name__ == "__main__":
    unittest.main()
